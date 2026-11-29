"""Private columnar evolutionary facade, not a change to published 2.0.0.

Same native boosters, two genuine native families, current-parent OOF diagnosis,
two executable operators, verified SEARCH acceptance, final frozen-program
Optuna and explicit all-input refit. No source dataset JSON materialization.
"""
from array import array
from collections import Counter,OrderedDict
import copy
from dataclasses import asdict,replace
import gc
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import time
from .booster import BinaryHistogramBooster
from .config import AlgorithmGenome,HyperParams
from .persistence import decode_json_bytes,LoadLimits,decode_booster,decode_multiclass_booster,atomic_text,regular_file_size,read_regular_bytes
from .artifact_paths import local_artifact_path
from .scalable_data import Input,Table,Encoder,Resources,scalar
from .scalable_backend import ScalableBackend
from .operation_limits import OperationDeadlineExceeded,OperationReservationExceeded
from .scalable_receipts import Ledger,verify as verify_receipts,data_identity,encoder_digest
from .prepared_bins import BinCache
from .resource_plan import fit_plan,memory_allowance,inference_seconds,io_seconds,memory_snapshot,numeric_capacity_plan
from .scalable_target import detect_target,label_scalar,compact_oof_train_indices
from .source_markers import controlled_source
from ._experimental.target import _split
from ._experimental.sampling import bootstrap,oof_folds
from .product_quality import ProductView,classify_change,executable_changes,prediction_identity,relative_loss_reduction,structural_decision

_PACKAGE=Path(__file__).resolve().parent
_ENGINE_SHA256=hashlib.sha256((_PACKAGE/'_experimental/manifest.json').read_bytes()).hexdigest()


def verify_source_identity():
    raw=(_PACKAGE/'_experimental/manifest.json').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=_ENGINE_SHA256:raise ImportError('Changed source manifest since import')
    m=json.loads(raw)
    actual={p.relative_to(_PACKAGE).as_posix() for p in _PACKAGE.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    if actual!=set(m['files'])|{'_experimental/manifest.json'}:raise ImportError('Missing/unexpected private runtime source')
    for n,h in m['files'].items():
        if hashlib.sha256((_PACKAGE/n).read_bytes()).hexdigest()!=h:raise ImportError('Changed private engine source')


def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()
def point_loss(task,y,p):
    # Invalid internal predictions must stop selection, not become an apparently
    # excellent loss through NaN comparison/clipping or zip truncation.
    if task not in ('binary','multiclass','regression') or not len(y) or len(y)!=len(p):raise ValueError('Known task and nonempty aligned loss inputs required')
    if task=='regression':
        if any(not math.isfinite(a) or not math.isfinite(b) or not math.isfinite((a-b)**2) for a,b in zip(y,p)):raise ValueError('Finite regression loss inputs and squared errors required')
    elif task=='binary':
        if any(a not in (0,1) or not math.isfinite(b) or not 0<=b<=1 for a,b in zip(y,p)):raise ValueError('Binary labels and finite probabilities in [0,1] required')
    else:
        k=len(p[0])
        if k<2 or any(type(a) is not int or not 0<=a<k or len(b)!=k or any(not math.isfinite(v) or not 0<=v<=1 for v in b) or abs(math.fsum(b)-1)>1e-10 for a,b in zip(y,p)):raise ValueError('Aligned multiclass labels and finite probability simplexes required')
    if task=='regression':return array('d',((a-b)**2 for a,b in zip(y,p)))
    if task=='binary':return array('d',(-math.log(max(1e-15,min(1-1e-15,b if a else 1-b))) for a,b in zip(y,p)))
    return array('d',(-math.log(max(1e-15,min(1-1e-15,b[a]))) for a,b in zip(y,p)))
def risk(task,y,p):return statistics.mean(point_loss(task,y,p))


class _FoldTable(Table):
    """Fold-local storage with absolute source IDs for component and bootstrap receipts."""
    def __init__(self, columns, kinds, vocab, names, ids, positions=None, neutral=()):
        super().__init__(columns, kinds, vocab, len(ids), names, ids)
        self._positions = positions
        self._neutral = neutral

    def value(self, i, j):
        if j in self._neutral:
            return math.nan
        return self.columns[j][i if self._positions is None else self._positions[i]]

    def column(self, j):
        if j in self._neutral:
            from itertools import repeat
            return repeat(math.nan, self.n)
        values = self.columns[j]
        return iter(values) if self._positions is None else (values[i] for i in self._positions)

    def take(self, indices):
        absolute = array(self.indices.typecode)
        positions = array(self.indices.typecode)
        for i in indices:
            absolute.append(self.indices[i])
            positions.append(i if self._positions is None else self._positions[i])
        return _FoldTable(self.columns, self.kinds, self.vocab, self.names, absolute,
                          positions, self._neutral)


def _oof_declared_kinds(source):
    """An explicit dtype is schema; a list, object dtype or column name alone is not."""
    if source.fitted_kinds is not None:
        return tuple(source.fitted_kinds)
    kinds = []
    for j in range(source.width):
        dtype = source.X.dtypes.iloc[j] if source.frame else getattr(source.X, 'dtype', None)
        kind = getattr(dtype, 'kind', None)
        if str(dtype) in ('category', 'string', 'str') or kind == 'U':
            kinds.append('categorical')
        elif kind in ('b', 'i', 'u', 'f'):
            kinds.append('numeric')
        else:
            kinds.append(None)
    return tuple(kinds)


def _oof_tables(train, fit_rows, held_rows, declared_kinds, resources):
    """Build the OOF training input using only fit rows, preserving original row IDs.

    The held side borrows storage. An undeclared feature with no observations
    in training has no learnable split, so its held inputs stay missing too.
    """
    fit = train.take(fit_rows)
    held = train.take(held_rows)
    if not len(fit) or not len(held) or len(declared_kinds) != fit.width:
        raise ValueError('Nonempty aligned OOF training and held views required')
    # At most one owned fold is constructed per iteration. Reserve before
    # allocating each bounded column and incrementally for vocabulary workspace.
    workspace = len(fit) * (8 * fit.width + 8) + fit.width * 512
    resources.reserve(workspace, 'Fold-local typed columns and source row IDs')
    columns, kinds, vocab, neutral = [], [], [], set()
    retained_vocab_bytes = 0
    for j, stored_kind in enumerate(fit.kinds):
        declared = declared_kinds[j]
        if declared == 'numeric' and stored_kind != 'numeric':
            raise ValueError('Declared numeric OOF schema differs from source')
        categorical = declared == 'categorical' or stored_kind == 'categorical'
        values = array('I' if categorical else 'd')
        codes, words = {}, []
        observed = False
        for i, value in enumerate(fit.column(j)):
            if i % 4096 == 0:
                resources.check()
            if stored_kind == 'categorical':
                if value == 0:
                    values.append(0)
                    continue
                observed = True
                if value not in codes:
                    resources.reserve(workspace + retained_vocab_bytes + (len(codes) + 1) * 192,
                                      'Fold-local category remapping')
                    codes[value] = len(words) + 1
                    words.append(fit.vocab[j][value - 1])
                values.append(codes[value])
            elif categorical:
                # A string dtype with no values can have only numeric NaN in
                # the storage parser. Keep its declared empty categorical schema.
                if not math.isnan(value):
                    raise ValueError('Declared categorical OOF schema differs from source')
                values.append(0)
            else:
                values.append(value)
                if not observed and not math.isnan(value):
                    observed = True
        if not observed and declared is None:
            neutral.add(j)
            if categorical:
                values = array('d', [math.nan]) * len(fit)
                categorical = False
        columns.append(values)
        kinds.append('categorical' if categorical else 'numeric')
        vocab.append(tuple(words))
        retained_vocab_bytes += sys.getsizeof(vocab[-1])
    local = _FoldTable(tuple(columns), tuple(kinds), tuple(vocab), fit.names, fit.indices)
    # The per-fit preparation cache otherwise assumes that columns belong to
    # the original table. Strings in these local dictionaries are borrowed.
    local._owned_fold_bytes = (sum(map(sys.getsizeof, columns)) + sum(map(sys.getsizeof, vocab))
                               + sum(map(sys.getsizeof, (local.columns, local.kinds, local.vocab))))
    if neutral:
        held_kinds = tuple('numeric' if j in neutral else kind for j, kind in enumerate(held.kinds))
        held_vocab = tuple(() if j in neutral else words for j, words in enumerate(held.vocab))
        held = _FoldTable(held.columns, held_kinds, held_vocab, held.names, held.indices,
                          positions=held.indices, neutral=frozenset(neutral))
    # The Bag member observer verifies its receipts on this exact complement.
    # These references live only for held scoring; the observer stores indices.
    held._oof_origin = (train, local, declared_kinds)
    return local, held


class _PreparedInputs:
    """Call-local, bounded encoders/maps; exact identities include labels and role.

    Borrowed raw columns are already owned by the fit. Retained subset indices,
    encoder vocabularies and encoded maps are charged conservatively here.
    """
    def __init__(self,limit,check):
        if type(limit)is not int or limit<0 or not callable(check):raise ValueError('Bounded preparation cache and resource check required')
        self.limit=limit;self.check=check;self.entries=OrderedDict();self.bytes=0
        self.hits=0;self.misses=0;self.evictions=0;self.peak=0
    def _size(self,encoder,encoded):
        total=2048+sys.getsizeof(encoder.columns)+sys.getsizeof(encoded.order)+sum(sys.getsizeof(v)for v in encoded.order)
        total+=sys.getsizeof(encoded.maps)+sys.getsizeof(encoded._nominal_sizes)
        total+=sum(sys.getsizeof(k)+sys.getsizeof(v)for k,v in encoded._nominal_sizes.items())
        for column in encoder.columns:
            self.check();total+=sys.getsizeof(column)
            words=column.get('vocabulary',());total+=sys.getsizeof(words)
            for i,word in enumerate(words):
                if i%4096==0:self.check()
                total+=sys.getsizeof(word)+16
        for key,values in encoded.maps.items():
            self.check();total+=sys.getsizeof(key)+sys.getsizeof(values)+len(values)*sys.getsizeof(0)
        if encoded.source.indices is not None:total+=sys.getsizeof(encoded.source.indices)
        total += getattr(encoded.source, '_owned_fold_bytes', 0)
        if encoder.names is not None:total+=sys.getsizeof(encoder.names)+sum(sys.getsizeof(v)for v in encoder.names)
        return total
    def get(self,table,identity):
        self.check()
        fields={'schema','source_sha256','schema_sha256','effective_indices_sha256','labels_sha256','rows','features','role','byteorder','label_typecode'}
        if (type(identity)is not dict or set(identity)!=fields or identity['schema']!='SCALABLE_DATA_ID_1'
                or identity['role']not in('TRAIN','TRAIN_FULL')or identity['rows']!=len(table)or identity['features']!=table.width):
            raise ValueError('Exact owned training-preprocessing identity required')
        key=digest(identity)
        if key in self.entries:
            self.hits+=1;entry=self.entries.pop(key);self.entries[key]=entry
            return entry[:3]
        self.misses+=1;encoder=Encoder().fit(table);encoded=encoder.transform(table)
        value=(encoder,encoded,encoder_digest(encoder));size=self._size(encoder,encoded)
        while self.entries and (len(self.entries)>=3 or self.bytes+size>self.limit):
            _,old=self.entries.popitem(last=False);self.bytes-=old[3];self.evictions+=1
        if size<=self.limit:
            self.entries[key]=(*value,size);self.bytes+=size;self.peak=max(self.peak,self.bytes)
        return value
    def report(self):
        return dict(hits=self.hits,misses=self.misses,evictions=self.evictions,retained_bytes=self.bytes,peak_retained_bytes=self.peak,limit_bytes=self.limit,
                    scope='CALL_LOCAL_EXACT_SOURCE_INDICES_LABELS_SCHEMA_ROLE;borrowedrawcolumnsnotchargedtwice')
    def clear(self):self.entries.clear();self.bytes=0
def available_memory():
    try:
        import os
        if os.name=='nt':
            import ctypes
            class Status(ctypes.Structure):_fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','available','page_total','page_available','virtual_total','virtual_available','extended')]
            s=Status();s.length=ctypes.sizeof(s)
            if not ctypes.WinDLL('kernel32',use_last_error=True).GlobalMemoryStatusEx(ctypes.byref(s)):raise OSError('RAM query')
            return s.available
        return os.sysconf('SC_AVPHYS_PAGES')*os.sysconf('SC_PAGE_SIZE')
    except (OSError,ValueError,AttributeError):return 512*1024**2


class Family:
    def __init__(self,task,genome,params,encoder,models,family):self.task,self.genome,self.params,self.encoder,self.models,self.family=task,genome,params,encoder,models,family
    def probabilities(self,table,resources=None):
        if not self.models or not len(table):raise ValueError('Nonempty family and observations required')
        k=self.models[0].n_classes if self.task=='multiclass' else 1
        if resources is None:resources=managed_resources('auto',inference_seconds(len(table),table.width,sum(len(m.trees) for m in self.models),self.params.max_depth))
        output_bytes=len(table)*(64+40*k if self.task=='multiclass' else 40)+64
        member_row_bytes=64+40*k if self.task=='multiclass' else 40
        row_bytes=table.width*32+len(self.models)*member_row_bytes+256
        resources.reserve(output_bytes+row_bytes*4,'Family prediction output and member workspace')
        batch=max(1,min(16384,(resources.bytes_limit-output_bytes)//max(1,row_bytes*4)));result=[]
        for start in range(0,len(table),batch):
            resources.check();stop=min(len(table),start+batch);block=table if start==0 and stop==len(table) else table.take(range(start,stop));X=self.encoder.transform(block);parts=[]
            for model in self.models:
                resources.check();parts.append(model.predict_raw(X) if self.task=='regression' else model.predict_proba(X))
            # Preserve original member order and math.fsum for each observation.
            if self.task=='multiclass':result.extend([[math.fsum(v[i][j] for v in parts)/len(parts) for j in range(k)] for i in range(len(block))])
            else:result.extend([math.fsum(v[i] for v in parts)/len(parts) for i in range(len(block))])
            del parts,X,block
        resources.check();return result
    def packet(self):return dict(task=self.task,family=self.family,genome=self.genome.to_dict(),params=asdict(self.params),encoder=self.encoder.state(),members=[m.to_dict() for m in self.models])


def _decode_family_packet(value,classes,resources,limit,*,report):
    """Validate each unique weight packet;operation metadata is shared by a bundle.

    No persistent verification cache or caller-supplied bypass token is used.
    Every encoder,parameter,class,tree and frozen program is still validated.
    """
    if (type(value)is not dict or set(value)!={'task','family','genome','params','encoder','members'}
        or value['task']not in('binary','multiclass','regression')or value['family']not in('boost','bag')):raise ValueError('Exact native model fields')
    enc=Encoder.from_state(value['encoder'],resources);hp=HyperParams(**value['params']);genome=AlgorithmGenome(**value['genome'])
    if report is not None:
        from .scalable_receipts import validate_frozen_program
        validate_frozen_program(report,genome.to_dict())
    if type(classes)is not list:raise ValueError('Typed class-label list required')
    if value['task']=='regression':
        if classes:raise ValueError('Regression class labels must be empty')
    else:
        normalized=[label_scalar(c)for c in classes]
        if any(c is None for c in normalized)or not(all(type(c)is str for c in normalized)or all(type(c)in(int,float)for c in normalized)):raise ValueError('Consistent finite scalar class labels required')
        if normalized!=sorted(set(normalized))or len(classes)<2 or value['task']=='binary'and len(classes)!=2:raise ValueError('Distinct canonical task-compatible class labels required')
    if type(value['members'])is not list or len(value['members'])!=(1 if value['family']=='boost'else hp.n_estimators):raise ValueError('Exact bounded family members')
    from .native_lab_backend import bind_backend
    nominal={i:len(c['vocabulary'])for i,c in enumerate(enc.columns)if c['kind']=='categorical'};backend=bind_backend()(nominal);models=[]
    for raw in value['members']:
        resources.check();actual=hp if value['family']=='boost'else replace(hp,n_estimators=1,learning_rate=1.)
        limits=LoadLimits(max_features=len(enc.columns),max_trees=actual.n_estimators*(len(classes)if value['task']=='multiclass'else 1),max_nodes=limit,max_thresholds=limit)
        model=decode_multiclass_booster(raw,actual,backend,len(classes),'softmax',limits,genome=genome)if value['task']=='multiclass'else decode_booster(raw,genome,actual,backend,limits,objective='squared_error'if value['task']=='regression'else'binary_logloss')
        if model.n_features_!=len(enc.columns):raise ValueError('Model/encoder feature mismatch')
        models.append(model);resources.check()
    return Family(value['task'],genome,hp,enc,models,value['family'])


def _shared_provider_identity(factory):
    # The bound factory, not the class of its caller, selects the actual provider.
    # Automatic structured acquisition deliberately switches it to Python.
    from .native_lab_backend import NativeSession
    if factory is ScalableBackend:
        return {'implementation':'python'}
    session=getattr(factory,'__self__',None)
    if type(session) is not NativeSession or getattr(factory,'__func__',None) is not NativeSession.create:
        raise ValueError('Unknown provider for shared completed acquisitions')
    binary=session.binary_sha256
    if (type(binary) is not str or len(binary)!=64 or any(c not in '0123456789abcdef' for c in binary)
            or type(session.histogram_only) is not bool):
        raise ValueError('Unattested native provider for shared completed acquisitions')
    return {'implementation':'native_histogram' if session.histogram_only else 'native_full',
            'binary_sha256':binary}


def _shared_members_match(family,provider):
    from .native_lab_backend import NativeBackend,NativeHistogramBackend
    if not family.models:return False
    for member in family.models:
        backend=member.backend
        if provider['implementation']=='python':
            if type(backend) is not ScalableBackend:return False
        else:
            expected=NativeHistogramBackend if provider['implementation']=='native_histogram' else NativeBackend
            if type(backend) is not expected or _shared_provider_identity(backend.session.create)!=provider:
                return False
    return True


def _paired_training_context(parent, child):
    from .scalable_receipts import paired_training_contexts
    left, right = parent._comparison_context, child._comparison_context
    if parent.task != child.task or parent.family != child.family or parent.params != child.params:
        return False
    if not paired_training_contexts(left,right,task=parent.task,family=parent.family,
            parent_program=parent.genome.to_dict(),child_program=child.genome.to_dict(),
            parameters=asdict(parent.params),engine_sha256=_ENGINE_SHA256):
        return False
    return 'shared_acquisition' not in left or all(_shared_members_match(model,ctx['shared_acquisition']['provider'])
                for model,ctx in ((parent,left),(child,right)))


def managed_resources(memory_budget,seconds,observer=None):
    observation=memory_snapshot(available_memory());observed=observation['effective_available_bytes'];res=Resources(memory_allowance(memory_budget,observed),seconds,observer)
    res.available_bytes_snapshot=observed;res.memory_observation=observation;res.base_commit=res.peak_commit=observation['process_private_bytes'];res.pressure_reader=lambda:memory_snapshot(available_memory());return res


def mutation_order(regions,guidance=True):
    """Research control changes only proposal order; OOF is still computed."""
    if type(guidance) is not bool:raise ValueError('Typed research guidance flag required')
    return ('split_program','growth_policy') if regions and guidance else ('growth_policy','split_program')


def pending_operator_programs(genome,parameters,genes,parent_sha256,seen):
    """Inspect executable eligibility without labels, predictions or OOF fits."""
    proposals=[]
    for gene in genes:
        if gene not in ('growth_policy','split_program'):
            raise ValueError('Unknown native structural operator')
        value=('OBJECTIVE_GAIN','BALANCE','MUL') if gene=='split_program' else 'depthwise'
        if getattr(genome,gene)==value:continue
        updates={gene:value}
        if gene=='growth_policy' and genome.growth_program:updates['growth_program']=()
        candidate=genome.mutate(**updates);identity=digest(candidate.to_dict())
        if (parent_sha256,identity) in seen:continue
        changes={gene:dict(before=genome.to_dict()[gene],after=candidate.to_dict()[gene])}
        active,inactive=executable_changes(changes,parameters)
        proposals.append(dict(gene=gene,program=identity,active=bool(active),inactive=inactive))
    return proposals


def diagnostic_class_support(labels,task):
    """Feasibility of the existing two disjoint stratified OOF folds.

    This is not a predictive filter or a SEARCH threshold. Each class must
    supply one observation to both held folds, so every complementary TRAIN
    also retains that class. Failure cannot justify discarding an existing P0.
    """
    if task not in ('binary','multiclass','regression'):raise ValueError('Known diagnostic task required')
    counts=sorted(Counter(labels).values()) if task!='regression' else [len(labels)]
    possible=bool(counts) and min(counts)>=2
    return dict(available=possible,required_per_class=2,class_counts=counts,
                reason=None if possible else 'INSUFFICIENT_TRAIN_CLASS_SUPPORT_FOR_DISJOINT_OOF')


def streaming_loss_regions(table,point,folds,resources,primary=None):
    n=len(table)
    if not n or len(point)!=n:raise ValueError('Aligned nonempty OOF point losses')
    if len(folds)<2:raise ValueError('At least two declared OOF folds required')
    resources.reserve(n+table.width*256,'Compact diagnostic masks and output metadata')
    if primary is None:primary=statistics.mean(point)
    groups=[]
    def checked_column(feature):
        for index,value in enumerate(table.column(feature)):
            if index%4096==0:resources.check()
            yield value
    for feature,kind in enumerate(table.kinds):
        resources.check()
        if kind=='categorical':
            resources.reserve(n+table.width*256+min(n,len(table.vocab[feature])+1)*192,'Nominal diagnostic mode dictionary')
            cut=Counter(checked_column(feature)).most_common(1)[0][0]
            mask=bytearray(value==cut for value in checked_column(feature))
        else:
            try:cut=statistics.mean(value for value in checked_column(feature) if math.isfinite(value))
            except statistics.StatisticsError:cut=0
            mask=bytearray(math.isfinite(value) and value>cut for value in checked_column(feature))
        contrasts=[]
        for held in folds:
            resources.check();selected=sum(mask[index] for index in held)
            if min(selected,len(held)-selected)>=8:
                first=statistics.mean(point[index] for index in held if mask[index])
                second=statistics.mean(point[index] for index in held if not mask[index])
                contrasts.append(first-second)
        if len(contrasts)==len(folds) and min(contrasts)>.02*primary+.01:
            groups.append(dict(feature=feature,fold_excess=contrasts))
    resources.check()
    return groups


_PARAMETERS_V1=('random_state','verbosity','time_budget','memory_budget','use_optuna','n_trials','max_mutations','refit_full','capacity','checkpoint_dir')
_PARAMETERS_V2=_PARAMETERS_V1+('n_jobs','mode','operators')
_PARAMETERS_V3=_PARAMETERS_V2
_ORDINARY_OPERATORS={'split_program:objective_balance':'split_program','growth_policy:depthwise':'growth_policy'}
_OPERATORS={**_ORDINARY_OPERATORS,'growth_program:frontier':'growth_policy'}


class _Scalable(ProductView):
    task='auto'
    def __init__(self,random_state=None,verbosity=0,*,time_budget='auto',memory_budget='auto',use_optuna=True,n_trials='auto',max_mutations=2,refit_full=True,capacity=None,checkpoint_dir='auto',n_jobs=1,mode='adaptive',operators='auto'):
        if random_state is not None and type(random_state) is not int or type(use_optuna) is not bool or type(refit_full) is not bool:raise ValueError('Integer seed or None and boolean stage controls required')
        if type(max_mutations) is not int or max_mutations<0:raise ValueError('Nonnegative integer mutation budget required')
        if n_trials!='auto' and (type(n_trials) is not int or n_trials<0):raise ValueError('Nonnegative integer trial budget or auto required')
        if n_jobs!='auto' and (type(n_jobs) is not int or n_jobs!=1):raise ValueError('This serial native controller supports n_jobs=1 or auto')
        if mode not in ('adaptive','baseline','research'):raise ValueError('Known baseline/adaptive/research mode required')
        automatic=type(operators)is str and operators=='auto'
        if mode=='baseline' and operators is not None and not automatic:raise ValueError('Baseline has no structural operators')
        if mode=='research' and operators!=('growth_policy:depthwise',):raise ValueError('Research requires explicit growth_policy:depthwise')
        if operators is not None and not automatic and (type(operators) is not tuple or not operators or any(type(v) is not str or v not in _OPERATORS for v in operators) or len(set(operators))!=len(operators)):raise ValueError('Distinct supported structural operators or explicit auto required')
        if operators is not None and 'growth_program:frontier'in operators and operators!=('growth_program:frontier',):raise ValueError('Experimental frontier has its own explicit two-rule scope')
        if time_budget!='auto' and (type(time_budget) not in (int,float) or not math.isfinite(time_budget) or time_budget<=0):raise ValueError('Positive finite time allowance or auto')
        if memory_budget!='auto' and (type(memory_budget) is not int or memory_budget<1):raise ValueError('Positive byte allowance or auto')
        if type(verbosity) is not int or not 0<=verbosity<=2 or capacity is not None and type(capacity) is not dict:raise ValueError('Typed verbosity/capacity')
        if capacity:replace(HyperParams(),**capacity)
        if checkpoint_dir is not None and (not isinstance(checkpoint_dir,(str,Path)) or isinstance(checkpoint_dir,str) and not checkpoint_dir):raise ValueError('Local checkpoint parent path, auto or None required')
        self.checkpoint_dir=checkpoint_dir
        self.random_state=random_state;self.verbosity=verbosity;self.time_budget=time_budget;self.memory_budget=memory_budget;self.use_optuna=use_optuna;self.n_trials=n_trials;self.max_mutations=max_mutations;self.refit_full=refit_full;self.capacity=capacity;self.n_jobs=n_jobs;self.mode=mode;self.operators=operators;self._observer=None
    def _resolved_controls(self):
        # Revalidate direct parameter edits before input access or allocation.
        type(self)(**self.get_params(deep=False))
        # Python's learner RNG accepts arbitrary integer seeds,but Optuna's
        # sampler uses NumPy RandomState. Reject that incompatibility before
        # screening/OOF/descendants instead of losing the fit after freeze.
        if self.use_optuna and self.random_state is not None and not 0<=self.random_state<2**32:
            raise ValueError('Optuna requires an integer seed in [0,2**32) or None')
        genes=() if self.mode=='baseline' else tuple(_OPERATORS[v] for v in self.operators) if self.operators is not None and self.operators!='auto' else tuple(_ORDINARY_OPERATORS.values())
        # Each of the two qualified operators changes a gene to one fixed value.
        # Along the single retained lineage at most m+(m-1)+...+1 children
        # can be attempted; duplicate parent/program pairs are never retrained.
        mutations=min(self.max_mutations,len(genes)*(len(genes)+1)//2)
        if self.operators==('growth_program:frontier',):mutations=min(self.max_mutations,2)
        introspection=getattr(self,'_research_introspection',None)
        if introspection is not None and self.mode!='baseline':
            proposed=introspection.attempt_limit(mutations,self.max_mutations)
            if type(proposed)is not int or not 0<=proposed<=self.max_mutations:
                raise ValueError('Introspection cannot expand the requested structural attempt budget')
            mutations=proposed
        branch_mutations=mutations
        parent_policy=getattr(self,'_research_parent_policy',None)
        if parent_policy is not None:mutations*=parent_policy.max_parents
        trials=(2 if self.n_trials=='auto' else self.n_trials) if self.use_optuna else 0
        return dict(mutations=mutations,branch_mutations=branch_mutations,trials=trials,genes=genes,families=('boost',) if self.mode=='baseline' else ('boost','bag'),
                    automatic_trial_policy='Conservative qualified count 2; numeric capacity and deadlines adapt to resources',
                    mutation_scope=getattr(introspection,'bank_scope','Maximum attempts under current finite monotone operator grammar; not requested accepted mutations'))
    def __sklearn_tags__(self):
        # Optional integration only; importing/training MorphTree needs no sklearn.
        from sklearn.utils import Tags,TargetTags,InputTags,ClassifierTags,RegressorTags
        classifier=self._estimator_type=='classifier'
        return Tags(estimator_type=self._estimator_type,target_tags=TargetTags(required=True),
                    input_tags=InputTags(allow_nan=True,categorical=True,string=True),
                    classifier_tags=ClassifierTags() if classifier else None,
                    regressor_tags=None if classifier else RegressorTags())
    def __sklearn_is_fitted__(self):return hasattr(self,'model_')
    def as_sklearn(self):
        """Optional array-output view for sklearn scoring/Pipeline; same native estimator."""
        from .sklearn_view import SklearnView
        return SklearnView(self)
    def _resources(self):
        return managed_resources(self.memory_budget,150 if self.time_budget=='auto' else self.time_budget,self._observer)
    def _bin_cache_limit(self,res):return min(32*1024**2,res.bytes_limit//8)
    def fit(self,X,y):
        previous=dict(self.__dict__);start=time.perf_counter();attempt_session=None;self.last_attempt_=dict(status='IN_PROGRESS',native_fits=0,OOF_fits=0,scalar_trees=0,Optuna_trials=0,cache_hits=0,events=[])
        self._ledger=Ledger();self._attempt_anchor=None;self._active_checkpoint_dir_=None;self._attempt_valid_parent=None
        self.diagnostic_profiles_={}
        for key in ('_research_initial_parent','_research_structural_before_numeric','_research_selected_before_refit','_research_refit_candidate'):
            self.__dict__.pop(key,None)
        self.last_attempt_['requested_stages']=dict(max_mutations=self.max_mutations,use_optuna=self.use_optuna,Optuna_trials=self.n_trials if self.use_optuna else 0,refit_full=self.refit_full,diagnostic_guidance=getattr(self,'_research_use_diagnosis',True))
        try:
            verify_source_identity();self._event('CALL_STARTED',engine_sha256=_ENGINE_SHA256,scope='PRIVATE_QUALITY019_NOT_PUBLISHED',requested_task=self.task)
            if getattr(getattr(self,'_research_introspection',None),'_automatic_assembly_binding',False):
                # A fresh public fit chooses from its new P0/TRAIN,never from a
                # previous automatic dispatch or its consumed source buffers.
                self.__dict__.pop('_research_introspection',None)
            from .refit_safety import before_fit
            before_fit(self)
            admission_shadow=getattr(self,'_research_admission_shadow',None)
            if admission_shadow is not None:
                from .experimental_admission import AdmissionShadow
                if type(admission_shadow)is not AdmissionShadow:raise ValueError('Exact experimental admission-shadow contract required')
                if admission_shadow.consumed:raise ValueError('Admission shadow session consumed;reattach current source units before another fit')
            adapter=getattr(self,'_research_introspection',None)
            kept_adapter=adapter is not None and not(getattr(adapter,'_ordinary_frontier_binding',False)and self.operators!=('growth_program:frontier',))
            if not kept_adapter and getattr(self,'report_',{}).get('experimental_introspection',{}).get('complete_procedure_policy'):
                raise ValueError('Loaded terminal-review model requires explicit current source-unit policy before another fit')
            if not kept_adapter and self.mode!='baseline'and self.max_mutations:
                saved_genome=getattr(getattr(self,'model_',None),'genome',None)
                saved_partition=False
                if saved_genome is not None and saved_genome.growth_program:
                    from .growth_program import GrowthProgram
                    saved_partition=GrowthProgram.parse(saved_genome.growth_program).root_selection!='gain32'
                auto_policy=getattr(self,'report_',{}).get('automatic_assembly',{})
                auto_partition=(self.operators=='auto'and auto_policy.get('schema')=='NATIVE_APPLICABILITY_ASSEMBLY_1'
                    and auto_policy.get('selection')=='native_frontier'
                    and auto_policy.get('capability_witness',{}).get('root_selection')=='partitions32')
                if (saved_partition or getattr(self,'report_',{}).get('experimental_introspection',{}).get('frontier_root_selection'))and not auto_partition:
                    raise ValueError('Loaded partition-frontier model restores inference;reattach its explicit root-allocation policy before evolutionary refit')
                if getattr(self,'report_',{}).get('experimental_introspection',{}).get('paired_prefix_policy'):
                    raise ValueError('Loaded paired-prefix model restores prediction/decisions only;configure a new estimator with the current independent-unit contract before refit')
            if self.operators==('growth_program:frontier',):
                from .experimental_introspection import NativeFrontierIntrospection
                if adapter is not None and not isinstance(adapter,NativeFrontierIntrospection):raise ValueError('Frontier operator requires its native-family diagnosis contract')
                if adapter is None or adapter._begun or getattr(adapter,'_session_consumed',False):
                    self._research_introspection=adapter.fresh_session()if adapter is not None else NativeFrontierIntrospection()
                self._research_introspection._ordinary_frontier_binding=True
            elif getattr(getattr(self,'_research_introspection',None),'_ordinary_frontier_binding',False):
                # Turning the explicit operator off must not retain a spent
                # adapter or silently reactivate experimental learning rules.
                self.__dict__.pop('_research_introspection',None)
            else:
                adapter=getattr(self,'_research_introspection',None)
                saved_policy=getattr(self,'report_',{}).get('experimental_introspection',{})
                auto_saved=(self.operators=='auto'and getattr(self,'report_',{}).get('automatic_assembly',{}).get('schema')=='NATIVE_APPLICABILITY_ASSEMBLY_1')
                if adapter is None and self.mode!='baseline'and self.max_mutations and saved_policy.get('format')=='PRIVATE_TYPED_SYNTHESIS_V1'and not auto_saved:
                    raise ValueError('Saved typed synthesis restores inference;reattach its explicit synthesis policy before evolutionary refit')
                if adapter is not None and(getattr(adapter,'_begun',False)or getattr(adapter,'_session_consumed',False)):
                    fresh=getattr(adapter,'fresh_session',None)
                    if not callable(fresh):raise ValueError('Consumed introspection requires a fresh session before training')
                    session=fresh()
                    if session is adapter or getattr(session,'_begun',False)or getattr(session,'_session_consumed',False):raise ValueError('Introspection must return an unconsumed independent fit session')
                    self._research_introspection=session
            saved_parents=getattr(self,'report_',{}).get('temporary_parents')
            if (self.mode!='baseline'and self.max_mutations and type(saved_parents)is dict
                    and saved_parents.get('format')=='TEMPORARY_PARENTS_V1'and getattr(self,'_research_parent_policy',None)is None):
                raise ValueError('Saved temporary-parent search requires a current original-unit group contract before evolutionary refit;reattach its explicit policy or disable evolution')
            attempt_session=getattr(self,'_research_introspection',None)
            type(self)(**self.get_params(deep=False))
            # Validate attached stage controls before the backend,input or any
            # P0 component can be accessed. This never expands a fit budget.
            self._resolved_controls()
            from .scalable_checkpoint import checkpoint_parent
            checkpoint_parent(self.checkpoint_dir)
            self._requested_random_state=self.random_state
            if self.random_state is None:
                import random
                self.random_state=random.SystemRandom().randrange(2**31)
            self.last_attempt_['effective_seed']=self.random_state
            self.last_attempt_['resolved_n_jobs']=1
            try:self._fit(X,y)
            except (OperationDeadlineExceeded,OperationReservationExceeded) as stopped:
                if self._attempt_valid_parent is None or stopped.owner is not self._res:raise
                from .parent_recovery import retain
                return retain(self,stopped,start)
            self.__dict__.pop('_retained_variants',None);self.__dict__.pop('_variant_selection',None);self.last_attempt_['status']='COMPLETED';self.last_attempt_['seconds']=time.perf_counter()-start;self.report_=self.last_attempt_
            from .scalable_receipts import validate_recorded_selection
            self.last_attempt_['selection_verification']=validate_recorded_selection(self.last_attempt_)
            if self.last_attempt_['native_fits']:
                from .scalable_checkpoint import commit
                try:commit(self,self.model_.packet(),self.classes_,self._res,final=True)
                except (OperationDeadlineExceeded,OperationReservationExceeded) as stopped:
                    if stopped.owner is not self._res:raise
                    self.last_attempt_['checkpoint_warning']=dict(status='MODEL_COMPLETE_CHECKPOINT_NOT_WRITTEN',error=type(stopped).__name__);self.__dict__.pop('checkpoint_path_',None)
            self.last_attempt_['seconds']=time.perf_counter()-start;self.__dict__.pop('_res',None)
            self.__dict__.pop('_interrupted_anchor',None);self.__dict__.pop('_interrupted_evidence',None)
            return self
        except BaseException as exc:
            if attempt_session is None:attempt_session=getattr(self,'_active_auto_session',None)
            anchor=self._attempt_anchor;evidence=getattr(self,'diagnostic_profiles_',{})
            attempt=self.last_attempt_;ledger=self._ledger
            # Restore fitted state before any fallible error reporting. A single
            # dictionary swap avoids exposing a cleared or partly restored state.
            self.__dict__=previous
            self.last_attempt_=attempt;self._interrupted_anchor=anchor;self._interrupted_evidence=evidence
            try:message=str(exc)
            except BaseException:message='<exception message unavailable>'
            attempt.update(status='STOPPED_NO_RETRY',error=type(exc).__name__,message=message,seconds=time.perf_counter()-start)
            if attempt['events']:
                try:
                    attempt['events'].append(ledger.emit('FIT_STOPPED',dict(error_type=type(exc).__name__)))
                    attempt['failure_receipt_status']='RECORDED_PARTIAL_CHAIN'
                except BaseException as receipt_error:
                    attempt['failure_receipt_status']='TERMINAL_EVENT_UNAVAILABLE'
                    attempt['failure_receipt_error']=type(receipt_error).__name__
            else:attempt['failure_receipt_status']='CALL_CHAIN_NOT_STARTED'
            raise
        finally:
            # Error/resource recovery can bypass structural freeze. Release
            # only the attempted session's raw input buffers,never synthesize
            # a FREEZE/ACCEPT or erase its receipts/previous accepted model.
            if attempt_session is None:attempt_session=getattr(self,'_active_auto_session',None)
            if attempt_session is not None:
                try:
                    release=getattr(attempt_session,'release_training_state',None)
                    if callable(release):release()
                except Exception as cleanup_error:
                    self.last_attempt_['diagnostic_cleanup_error']=dict(error_type=type(cleanup_error).__name__,scope='Raw diagnostic buffers may remain;original fit outcome preserved')
            self.random_state=previous['random_state']
            self.__dict__.pop('_requested_random_state',None)
            self.__dict__.pop('_active_auto_session',None)
            for key in ('_attempt_valid_parent','_attempt_valid_risk','_attempt_classes','_attempt_shape'):self.__dict__.pop(key,None)
    def _event(self,kind,**kw):
        if (getattr(self,'_require_terminal_reuse',False)and kind=='NATIVE_FIT_STARTED'
                and kw.get('phase')in('NUMERIC','REFIT_FULL')):
            raise ValueError('Reviewed terminal completion cache miss;stop before duplicate native training')
        if getattr(self,'_diagnostic_pipeline_preview',False):
            if kind in ('NATIVE_FIT_STARTED','NATIVE_FIT_COMPLETED','CACHE_HIT'):
                kw=dict(kw,phase='DIAG_PIPELINE_'+kw['phase'])
            else:
                kw=dict(step=kind,evidence=kw);kind='PIPELINE_PREVIEW'
        self._ledger.ensure_capacity(1,owner=getattr(self,'_res',None),finalizing=getattr(self,'_receipt_finalization',False))
        self.last_attempt_['events'].append(self._ledger.emit(kind,kw))
    def _ordinary_context_guard(self):
        # An active or orphaned scientific/quota context must never fall through
        # to ordinary memory data. The legacy scientific API owns those contexts.
        from .api import ACTIVE, PUBLIC_SCOPE
        from ._experimental.admission import CURRENT, AdmissionError
        from ._experimental.producer import PIPE_CURRENT
        if any(value.get() is not None for value in (ACTIVE,CURRENT,PIPE_CURRENT,PUBLIC_SCOPE)):
            raise AdmissionError({'status':'REJECTED','reason':'CONTROLLED_EXECUTION_CONTEXT_CANNOT_FALL_THROUGH_TO_ORDINARY_DATA'})

    def _fit(self,X,y):
        self._ordinary_context_guard()
        from .native_lab_backend import bind_backend
        backend_factory=bind_backend()
        if any(controlled_source(obj) for obj in (X,y)):raise ValueError('Controlled sources cannot use this ordinary experimental input path')
        controls=self._resolved_controls();mutations=controls['mutations'];trials=controls['trials'];self.last_attempt_['resolved_controls']=controls
        res=self._resources();self._res=res;tick=time.perf_counter();source=Input(X)
        hp=replace(HyperParams(n_estimators=2,learning_rate=1.,max_leaves=5,max_depth=3,max_bins=15,min_samples_leaf=4,row_fraction=1.,feature_fraction=1.),**(self.capacity or {}))
        available=res.available_bytes_snapshot
        plan=fit_plan(source.n,source.width,1 if self.task=='regression' else 2,hp,mutations,trials,self.refit_full,available,self.time_budget,res.bytes_limit)
        res.configure_time(plan['seconds']);self.last_attempt_['resource_plan']=plan
        res.reserve(source.n*source.width*10+source.n*(256+80*(1 if self.task=='regression' else 2))+source.width*512,'Minimum configured fit workspace before target/feature allocation')
        task,targets,classes=detect_target(y,self.task,res.check,reserve=res.reserve)
        if len(targets)!=source.n:raise ValueError('Aligned X/y required')
        k=len(classes) if task!='regression' else 1
        plan=fit_plan(source.n,source.width,k,hp,mutations,trials,self.refit_full,available,self.time_budget,res.bytes_limit)
        plan=numeric_capacity_plan(plan,hp,mutations,trials,self.refit_full,'n_estimators' in (self.capacity or {}))
        plan['memory_mode']='auto' if self.memory_budget=='auto' else 'explicit'
        plan['memory_observation']=res.memory_observation
        res.configure_time(plan['seconds']);self.last_attempt_['resource_plan']=plan;self._event('RESOURCE_PLAN',plan=plan)
        res.reserve(plan['estimated_workspace_bytes'],'Conservative fit workspace before feature allocation')
        raw=Table.read(source,res)
        self._event('INPUT_PREPARED',rows=len(raw),features=raw.width,seconds=time.perf_counter()-tick,storage_bytes=raw.storage_bytes,input_identity=data_identity(raw,targets,'USER_INPUT'))
        role_adapter=getattr(self,'_research_introspection',None);partition=getattr(role_adapter,'partition_training',None)
        role_plan=None if partition is None else partition(raw,targets,self.random_state,res,use_optuna=self.use_optuna,refit_full=self.refit_full,parent_policy=getattr(self,'_research_parent_policy',None),parameters=hp)
        configure_terminal=getattr(role_adapter,'validate_completion_settings',None)
        if configure_terminal is not None:configure_terminal(use_optuna=self.use_optuna,refit_full=self.refit_full,
            trials=trials,capacity=self.capacity,guard=getattr(self,'_research_refit_guard',False),plan=plan)
        terminal_source=getattr(role_adapter,'terminal_source',None)
        refit_source,refit_targets=(raw,targets)if terminal_source is None else terminal_source(raw,targets,res)
        ti,si=_split(targets,task,self.random_state)if role_plan is None else role_plan
        train,search=raw.take(ti),raw.take(si);ty=array(targets.typecode,(targets[i] for i in ti));sy=array(targets.typecode,(targets[i] for i in si))
        admission_shadow=getattr(self,'_research_admission_shadow',None)
        if admission_shadow is not None:
            res.reserve(len(si)*48,'Experimental admission paired-loss buffers')
            admission_shadow.bind(ti,si,len(raw))
        parent_policy=getattr(self,'_research_parent_policy',None)
        if parent_policy is not None and len(parent_policy.groups)!=len(raw):raise ValueError('Temporary-parent original groups must align with the input')
        if parent_policy is not None and {parent_policy.groups[i] for i in ti}&{parent_policy.groups[i] for i in si}:raise ValueError('Original groups overlap TRAIN and SEARCH; uncertainty contract cannot be used')
        search_units=list(si) if parent_policy is not None else None
        del ti,si
        self._attempt_shape=dict(rows=len(raw),train=len(train),search=len(search),features=raw.width,storage=raw.storage_bytes);self._attempt_classes=classes
        cache={};prepared=BinCache(self._bin_cache_limit(res),res.check);task_classes=k
        prepared_inputs=_PreparedInputs(min(16*1024**2,res.bytes_limit//16),res.check)
        def acquire(family,table,labels,genome,params,phase,seed):
            res.check();identity=data_identity(table,labels,'TRAIN_FULL' if phase=='REFIT_FULL' else 'TRAIN')
            # A return from OOF can reuse its earlier exact TRAIN encoding.
            # Full-data refit has a distinct identity and vocabulary.
            enc,encoded,preprocessing=prepared_inputs.get(table,identity)
            key=digest(dict(data=identity,preprocessing_sha256=preprocessing,task=task,family=family,genome=genome.to_dict(),params=asdict(params),seed=seed,engine_sha256=_ENGINE_SHA256))
            if key in cache:
                self.last_attempt_['cache_hits']+=1;self._event('CACHE_HIT',phase=phase,family=family,rows=len(table),cache_key=key);return cache[key]
            from .family_training import member_inputs
            models=[];components=[]
            for member,actual,xx,yy in member_inputs(family,task,params,seed,table,labels,enc,encoded,res.check):
                self.last_attempt_['native_fits']+=1;self.last_attempt_['OOF_fits']+=phase=='OOF';self.last_attempt_['scalar_trees']+=actual.n_estimators*(k if task=='multiclass' else 1)
                actual_table=xx.source;effective_rows=hashlib.sha256(memoryview(actual_table.indices)).hexdigest() if actual_table.indices is not None else digest(dict(range_start=0,range_stop=len(actual_table)))
                effective_labels=hashlib.sha256(memoryview(yy)).hexdigest();component=digest(dict(request=key,member=member,effective_rows=effective_rows,effective_labels=effective_labels,seed=seed+member,params=asdict(actual)))
                if mutations:
                    components.append((effective_rows,effective_labels,seed+member,digest(asdict(actual))))
                self._event('NATIVE_FIT_STARTED',ordinal=self.last_attempt_['native_fits'],phase=phase,rows=len(yy),source_rows=len(table),family=family,cache_key=key,component_key=component,effective_rows_sha256=effective_rows,effective_labels_sha256=effective_labels,seed=seed+member,params_sha256=digest(asdict(actual)),preprocessing_sha256=preprocessing,program_sha256=digest(genome.to_dict()),role=identity['role'],reserved_scalar_trees=actual.n_estimators*(k if task=='multiclass' else 1))
                res.check()
                model=BinaryHistogramBooster(genome,actual,seed+member,backend_factory(encoded._nominal_sizes),memory_enabled=False,objective='softmax' if task=='multiclass' else 'squared_error' if task=='regression' else 'binary_logloss',n_classes=k if task=='multiclass' else None)
                preparation_identity=dict(source_sha256=identity['source_sha256'],schema_sha256=identity['schema_sha256'],effective_rows_sha256=effective_rows,effective_labels_sha256=effective_labels,preprocessing_sha256=preprocessing,engine_sha256=_ENGINE_SHA256)
                token=prepared.bind(xx,preparation_identity,'TRAIN_FULL' if phase=='REFIT_FULL' else 'OOF_TRAIN' if phase=='OOF' else 'TRAIN')
                res.physical_boundary()
                tick=time.perf_counter()
                if genome.growth_program:
                    from .growth_program import operation_scope
                    with operation_scope(res.check):model.fit(xx,yy,callback=lambda *_:res.check() or True,prepared_data=token)
                else:model.fit(xx,yy,callback=lambda *_:res.check() or True,prepared_data=token)
                assert len(model.trees)==actual.n_estimators*(k if task=='multiclass' else 1)
                self._event('NATIVE_FIT_COMPLETED',ordinal=self.last_attempt_['native_fits'],phase=phase,seconds=time.perf_counter()-tick,component_key=component,actual_scalar_trees=len(model.trees));models.append(model)
            fitted=Family(task,genome,params,enc,models,family)
            fitted._comparison_context=dict(TRAIN=identity,seed=seed,preprocessing_sha256=preprocessing,
                                            component_scope_sha256=digest(components))
            cache[key]=fitted;return fitted
        def completed_acquire_body(family,table,labels,genome,params,phase,seed):
            # Optional operational reuse is outside the exact certified learner
            # entry above. Every physical fit still executes that acquire body.
            shared=getattr(self,'_research_completed_acquisitions',None)
            if shared is None:
                try:self._ledger.ensure_capacity(2*(1 if family=='boost'else params.n_estimators),owner=res)
                except OperationReservationExceeded:
                    # Only near the receipt ceiling,resolve an exact completed
                    # cache hit before rejecting new work. No learner is entered.
                    res.check();identity=data_identity(table,labels,'TRAIN_FULL'if phase=='REFIT_FULL'else'TRAIN')
                    enc,encoded,preprocessing=prepared_inputs.get(table,identity)
                    key=digest(dict(data=identity,preprocessing_sha256=preprocessing,task=task,family=family,genome=genome.to_dict(),params=asdict(params),seed=seed,engine_sha256=_ENGINE_SHA256))
                    if key not in cache:raise
                    self._ledger.ensure_capacity(1,owner=res)
                return acquire(family,table,labels,genome,params,phase,seed)
            res.check();identity=data_identity(table,labels,'TRAIN_FULL'if phase=='REFIT_FULL'else'TRAIN')
            enc,encoded,preprocessing=prepared_inputs.get(table,identity)
            key=digest(dict(data=identity,preprocessing_sha256=preprocessing,task=task,family=family,genome=genome.to_dict(),params=asdict(params),seed=seed,engine_sha256=_ENGINE_SHA256))
            if key in cache:return acquire(family,table,labels,genome,params,phase,seed)
            provider=_shared_provider_identity(backend_factory)
            binding=dict(schema='SHARED_ACQUISITION_BACKEND_1',acquisition_sha256=key,provider=provider)
            shared_key=digest(binding)
            reused=shared.get(shared_key,phase=phase)
            if reused is not None:
                if type(reused)is not Family:raise ValueError('Exact native Family required for shared completed work')
                context=reused._comparison_context
                if context.get('shared_acquisition')!=binding or not _shared_members_match(reused,provider):
                    raise ValueError('Shared completed acquisition differs from its attested provider')
                if(reused.task!=task or reused.family!=family or reused.genome!=genome or reused.params!=params
                        or reused.encoder.state()!=enc.state()or context['TRAIN']!=identity or context['seed']!=seed
                        or context['preprocessing_sha256']!=preprocessing):
                    raise ValueError('Shared completed acquisition differs from exact current fit context')
                cache[key]=reused
            # The certified learner body is unchanged. Admit a true physical
            # miss here,after exact local/shared reuse has been resolved.
            if reused is None:self._ledger.ensure_capacity(2*(1 if family=='boost'else params.n_estimators),owner=res)
            else:self._ledger.ensure_capacity(1,owner=res)
            origin_start=len(self.last_attempt_['events'])
            fitted=acquire(family,table,labels,genome,params,phase,seed)
            if reused is None:
                if not _shared_members_match(fitted,provider):
                    raise ValueError('New shared acquisition differs from its active provider')
                fitted._comparison_context['shared_acquisition']=binding
                from .scalable_receipts import completed_origin
                fitted._completed_origin=completed_origin(fitted,self.last_attempt_['events'][origin_start:],_ENGINE_SHA256)
                shared.put(shared_key,fitted,phase=phase)
            elif hasattr(fitted,'_completed_origin'):
                self.last_attempt_.setdefault('completed_acquisition_origins',{})[key]=fitted._completed_origin
            return fitted
        def completed_acquire(family,table,labels,genome,params,phase,seed):
            nonlocal backend_factory
            if self.operators!='auto'or not genome.growth_program:
                return completed_acquire_body(family,table,labels,genome,params,phase,seed)
            # The provider was captured before screening. A nested backend
            # scope would neither replace that closure nor be valid inside an
            # explicit native scope. Select the known Python factory before
            # structured training,then restore the original provider always.
            previous_factory=backend_factory
            provider=getattr(previous_factory,'__module__','')+'.'+getattr(previous_factory,'__qualname__',type(previous_factory).__name__)
            routing=self.last_attempt_.setdefault('backend_routing',dict(schema='EXPLICIT_PROGRAM_BACKEND_ROUTING_1',
                ordinary_factory=provider,structured_factory='morphtree.scalable_backend.ScalableBackend',
                policy='AUTO_GROWTH_PROGRAM_PYTHON_BEFORE_ACQUIRE_NOT_ERROR_FALLBACK',
                native_path_qualified=False,programs={}))
            program=digest(genome.to_dict());key=phase+':'+program
            record=routing['programs'].setdefault(key,dict(phase=phase,program_sha256=program,
                provider='morphtree.scalable_backend.ScalableBackend',attempts=0,returned=0,failed=0,
                physical_components=0,cache_hits=0,wall_CPU_s=[0.,0.]))
            start=time.perf_counter(),time.process_time();before=self.last_attempt_['native_fits'],self.last_attempt_['cache_hits']
            record['attempts']+=1;backend_factory=ScalableBackend
            try:
                fitted=completed_acquire_body(family,table,labels,genome,params,phase,seed)
                if any(type(member.backend)is not ScalableBackend for member in fitted.models):
                    raise ValueError('Completed structured-program reuse differs from the explicitly planned Python backend')
                record['returned']+=1
                return fitted
            except BaseException as error:
                record['failed']+=1;record['last_error_type']=type(error).__name__
                raise
            finally:
                backend_factory=previous_factory
                record['physical_components']+=self.last_attempt_['native_fits']-before[0]
                record['cache_hits']+=self.last_attempt_['cache_hits']-before[1]
                record['wall_CPU_s'][0]+=time.perf_counter()-start[0]
                record['wall_CPU_s'][1]+=time.process_time()-start[1]
        base=AlgorithmGenome();tick=time.perf_counter();screen={};losses={};screen_predictions={};screen_outputs={};shadow_losses={}
        for name in controls['families']:
            model=completed_acquire(name,train,ty,base,hp,'SCREEN',self.random_state);screen[name]=model
            prediction=model.probabilities(search,res)
            if admission_shadow is None:losses[name]=risk(task,sy,prediction)
            else:
                shadow_losses[name]=point_loss(task,sy,prediction);losses[name]=statistics.mean(shadow_losses[name])
            if mutations:screen_predictions[name]=prediction_identity(prediction,task,res.check)
            if parent_policy is not None:screen_outputs[name]=prediction
            del prediction
            if not math.isfinite(losses[name]):raise ArithmeticError('Finite screening risk required')
            best=min(losses,key=lambda f:(losses[f],f));self._attempt_valid_parent=screen[best];self._attempt_valid_risk=losses[best];self.last_attempt_['screening_evaluated_losses']=dict(losses)
        family=min(losses,key=lambda f:(losses[f],f));current=screen[family];current_risk=losses[family]
        current_prediction=screen_predictions.get(family)
        search_identity=data_identity(search,sy,'SEARCH') if mutations else None
        self._event('SCREEN_COMPLETED',losses=losses,parent=family,seconds=time.perf_counter()-tick)
        screen_observer=getattr(getattr(self,'_research_introspection',None),'observe_screening',None)
        if screen_observer is not None:screen_observer(screen,losses,classes,selected=family)
        branch_names=[family]
        if parent_policy is not None:
            branch_names,parent_receipt=parent_policy.select(losses,screen_outputs,sy,task,search_units)
            self.last_attempt_['temporary_parents']=parent_receipt
            self._event('TEMPORARY_PARENT_SELECTION',**parent_receipt)
        screen_outputs.clear()
        self._research_initial_parent=current
        self._event('INITIAL_PROGRAM',family=family,program=current.genome.to_dict(),parameters=asdict(current.params))
        def retain_anchor(candidate,candidate_risk):
            if self._attempt_valid_parent is not None and self._attempt_valid_risk<candidate_risk:return
            self._attempt_valid_parent=candidate;self._attempt_valid_risk=candidate_risk
            self._attempt_anchor=dict(model=candidate.packet(),classes=classes,SEARCH=candidate_risk,source_role='TRAIN',final_refit=False)
            self.last_attempt_['last_verified_anchor']=dict(model_sha256=digest(candidate.packet()),SEARCH=candidate_risk,source_role='TRAIN',final_refit=False)
            from .scalable_checkpoint import commit
            commit(self,self._attempt_anchor['model'],classes,res,final=False)
        retain_anchor(current,current_risk)
        if self.operators=='auto'and self.mode=='adaptive'and mutations:
            if getattr(self,'_research_introspection',None)is None and parent_policy is None:
                from .family_contracts import automatic_assembly
                selected_at=time.perf_counter(),time.process_time()
                self.last_attempt_['automatic_assembly']=dict(schema='NATIVE_APPLICABILITY_ASSEMBLY_1',
                    reason='DISPATCH_INTERRUPTED_NO_RESULT',automatic_integration_qualified=False,predictive_qualification=False)
                try:
                    selected_adapter,assembly=automatic_assembly(current,train,ty,self.random_state,res)
                    self.last_attempt_['automatic_assembly']=assembly
                finally:
                    self.last_attempt_['automatic_assembly']['wall_CPU_s']=[time.perf_counter()-selected_at[0],time.process_time()-selected_at[1]]
                if selected_adapter is not None:
                    self._research_introspection=selected_adapter;self._active_auto_session=selected_adapter
            else:
                self.last_attempt_['automatic_assembly']=dict(schema='NATIVE_APPLICABILITY_ASSEMBLY_1',selection='EXPLICIT_POLICY_OVERRIDE',
                    reason='Existing explicit introspection/parent contract takes precedence',automatic_integration_qualified=False,predictive_qualification=False)
        def evolve(current,current_risk,current_prediction,family,introspection):
            seen=set();diagnoses={}
            current_shadow_losses=shadow_losses.get(family)
            if introspection is not None:
                introspection.resources=res
                introspection.begin(task,classes,train,ty,self.random_state)
                introspection.anchor(current)
            structural_stop='MUTATION_ATTEMPT_LIMIT' if mutations else 'STRUCTURAL_SEARCH_DISABLED'
            for generation in range(controls['branch_mutations']):
                parent=digest(current.packet())
                pending=pending_operator_programs(current.genome,asdict(current.params),controls['genes'],parent,seen)
                if introspection is not None:
                    ordinary_pending=pending
                    pending=introspection.pending(current,controls['genes'],parent,seen,pending)
                    if (not pending and generation==0 and getattr(introspection,'_automatic_assembly_binding',False)
                            and self.last_attempt_.get('automatic_assembly',{}).get('selection')=='typed_composed'):
                        # An empty first typed bank must not silently erase the
                        # ordinary operators. Once P1 is accepted,its typed
                        # prefix keeps the original extension/stop contract.
                        introspection.freeze(current,'NO_APPLICABLE_FIRST_TYPED_PROPOSAL')
                        self.last_attempt_['automatic_assembly']['fallback']='ORDINARY_AFTER_EMPTY_FIRST_TYPED_BANK'
                        self.last_attempt_['automatic_assembly']['typed_fallback_evidence']=introspection.receipt()
                        self.__dict__.pop('_research_introspection',None);introspection=None;pending=ordinary_pending
                if not pending:
                    structural_stop=introspection.exhaustion_reason('NO_UNTRIED_ELIGIBLE_OPERATOR') if introspection is not None else 'NO_UNTRIED_ELIGIBLE_OPERATOR';break
                active_remaining=any(item['active'] for item in pending)
                needs_diagnosis=active_remaining and (introspection is None or introspection.requires_OOF())
                if needs_diagnosis and parent not in diagnoses:
                    support=diagnostic_class_support(ty,task)
                    if not support['available']:
                        # Preserve the legitimately trained/selected parent. No
                        # OOF learner, child or fabricated diagnosis is produced.
                        self.last_attempt_['diagnostic_unavailable']=dict(parent_sha256=parent,task=task,**support)
                        if introspection is not None:introspection.unavailable(current,support)
                        structural_stop=support['reason'];break
                    tick=time.perf_counter();folds=oof_folds(ty,task,self.random_state);oof=[None]*len(ty)
                    declared_kinds = _oof_declared_kinds(source)
                    for held in folds:
                        ids = compact_oof_train_indices(len(ty), held, res)
                        fold_train, fold_held = _oof_tables(train, ids, held, declared_kinds, res)
                        fold = completed_acquire(family, fold_train, array(ty.typecode, (ty[i] for i in ids)),
                                                 current.genome, hp, 'OOF', self.random_state)
                        pred = fold.probabilities(fold_held, res)
                        del fold_train, fold_held
                        self._event('OOF_FOLD',parent_sha256=parent,program_sha256=digest(current.genome.to_dict()),fit_rows=len(ids),held_rows=len(held),disjoint=True,encoder_sha256=digest(fold.encoder.state()),fit_indices_sha256=hashlib.sha256(array('Q',ids)).hexdigest(),held_indices_sha256=hashlib.sha256(array('Q',held)).hexdigest())
                        for i,p in zip(held,pred):oof[i]=p
                    point=point_loss(task,ty,oof);primary=statistics.mean(point)
                    groups=streaming_loss_regions(train,point,folds,res,primary)
                    diagnoses[parent]=dict(parent_sha256=parent,task=task,OOF_primary=primary,fold_rows=list(map(len,folds)),TRAIN_only=True,fold_encoder_local=True,OOF_scope='CONDITIONAL_ON_SELECTED_PROGRAM',whole_adaptive_procedure_OOF=False,features_examined=train.width,regions=groups,causal_status='HEURISTIC_UNCONFIRMED',seconds=time.perf_counter()-tick)
                    self.diagnostic_profiles_[parent]=diagnoses[parent]
                    if introspection is not None:introspection.diagnose(current,oof,folds,pending,train,ty,res)
                    profile=diagnoses[parent]
                    self._event('DIAGNOSIS',**{key:value for key,value in profile.items() if key!='regions'},region_count=len(groups),profile_sha256=digest(profile));del oof,point,folds
                if needs_diagnosis:
                    diag=diagnoses[parent];order=mutation_order(diag['regions'],getattr(self,'_research_use_diagnosis',True))
                else:
                    if active_remaining:
                        self._event('DIAGNOSIS_NOT_REQUESTED',generation=generation,parent_sha256=parent,
                                    reason=getattr(introspection,'no_OOF_reason','FROZEN_BLIND_POLICY'),OOF_fits=0,active_operator_count=sum(item['active'] for item in pending))
                    else:
                        self._event('DIAGNOSIS_SKIPPED',generation=generation,parent_sha256=parent,
                                    reason='ALL_REMAINING_OPERATORS_PROVED_INACTIVE',OOF_fits=0,
                                    inactive_operator_proofs=[{k:item[k] for k in ('gene','program','active','inactive')} for item in pending])
                    order=tuple(dict.fromkeys(item['gene'] for item in pending))
                if introspection is not None:
                    review=getattr(introspection,'nominate_complete_procedure',None)
                    if review is not None:
                        def probe_diagnostic(genome,parameters):
                            before=self.last_attempt_['native_fits']
                            fitted=completed_acquire(family,train,ty,genome,parameters,'DIAG_PIPELINE_CHILD',self.random_state)
                            return dict(model=fitted,new_components=self.last_attempt_['native_fits']-before)
                        def complete_diagnostic(candidate):
                            baseline=dict(native=self.last_attempt_['native_fits'],trees=self.last_attempt_['scalar_trees'],trials=self.last_attempt_['Optuna_trials'])
                            fitted,value,full=self._complete_program(candidate,risk(task,sy,candidate.probabilities(search,res)),
                                family=family,train=train,ty=ty,search=search,sy=sy,raw=refit_source,targets=refit_targets,
                                hp=hp,plan=plan,trials=trials,res=res,acquire=completed_acquire,retain_anchor=lambda *_:None,preview=True)
                            return dict(model=fitted,SEARCH=value,full_refit_retained=full,
                                new_components=self.last_attempt_['native_fits']-baseline['native'],
                                new_trees=self.last_attempt_['scalar_trees']-baseline['trees'],
                                trial_proposals=self.last_attempt_['Optuna_trials']-baseline['trials'])
                        order=review(current,pending,order,generation,probe_diagnostic,complete_diagnostic,res)
                    native=None if review is not None else getattr(introspection,'nominate_native',None)
                    if review is None:
                        order=introspection.nominate(current,pending,order,generation)if native is None else native(current,pending,order,generation,
                            lambda genome,params:completed_acquire(family,train,ty,genome,params,getattr(introspection,'diagnostic_training_phase','DIAG_PROBE'),self.random_state),res)
                proposal=None
                for choice in order:
                    selected=next((v for v in pending if v.get('choice')==choice),None)
                    gene=selected['gene'] if selected is not None else choice
                    bundled=selected is not None and 'updates' in selected
                    if gene not in controls['genes'] and not bundled:continue
                    value=selected['value'] if selected is not None else ('OBJECTIVE_GAIN','BALANCE','MUL') if gene=='split_program' else 'depthwise'
                    updates=selected['updates'] if bundled else {gene:value}
                    if not bundled and gene=='growth_policy' and current.genome.growth_program:updates['growth_program']=()
                    candidate=current.genome.mutate(**updates)
                    if candidate==current.genome:continue
                    if bundled and (introspection is None or not introspection.validate_proposal(current,candidate,selected)):raise ValueError('Unregistered bundled structural proposal')
                    identity=digest(candidate.to_dict())
                    if (parent,identity) not in seen:proposal=candidate;seen.add((parent,identity));break
                if proposal is None:
                    structural_stop=getattr(introspection,'nomination_stop_reason','NO_UNTRIED_ELIGIBLE_OPERATOR');break
                parent_program=current.genome.to_dict();child_program=proposal.to_dict()
                parameters=asdict(current.params)
                kind,changes,numeric=classify_change(parent_program,child_program,parameters,asdict(hp))
                active,inactive=executable_changes(changes,parameters)
                requested=list(value) if isinstance(value,tuple) else value
                audit=dict(generation=generation,operator=gene,requested_change={gene:requested},
                           parent_program=parent_program,child_program=child_program,
                           parent_model_sha256=parent,changed_genes=changes,numeric_changes=numeric,classification=kind,
                           executable_changes=active,inactive_changes=inactive)
                if kind!='STRUCTURAL':
                    self._event('MUTATION_AUDIT',**audit,child_model_sha256=None,comparison=None,observed_child_program=None,
                                decision='NO_OP' if kind=='NO_OP' else 'REJECTED',
                                reason='REQUEST_NORMALIZED_TO_PARENT' if kind=='NO_OP' else 'NUMERIC_CHANGE_RESERVED_FOR_FINAL_TUNING')
                    continue
                if set(changes)!={gene} and not (bundled and set(changes)<=set(updates)):raise ValueError('Mutation operator must match the changed executable gene')
                if not active:
                    audit['classification']='SEMANTIC_EQUIVALENCE_PROVED'
                    self._event('MUTATION_AUDIT',**audit,child_model_sha256=None,comparison=None,observed_child_program=None,decision='NO_OP',
                                reason=inactive[gene])
                    continue
                tick=time.perf_counter();child=completed_acquire(family,train,ty,proposal,hp,'DESCENDANT',self.random_state)
                child_id=digest(child.packet())
                if introspection is not None and introspection.candidate(current,child) is False:
                    self._event('MUTATION_AUDIT',**audit,child_model_sha256=child_id,comparison=None,observed_child_program=child.genome.to_dict(),decision='NO_OP',reason='REQUESTED_TYPED_PARTITION_NOT_REALIZED')
                    continue
                paired_context=dict(parent=current._comparison_context,child=child._comparison_context,
                                    SEARCH=search_identity,metric='MSE' if task=='regression' else 'log-loss')
                applied=child.genome==proposal
                comparable=(child.family==current.family and child.task==current.task and child.params==current.params
                            and _paired_training_context(current,child))
                if not applied or not comparable:
                    self._event('MUTATION_AUDIT',**audit,child_model_sha256=child_id,comparison=paired_context,
                                observed_child_program=child.genome.to_dict(),decision='REJECTED',
                                reason='PROPOSED_PROGRAM_NOT_APPLIED' if not applied else 'UNPAIRED_TRAIN_OR_COMPONENT_CONTEXT')
                    raise ValueError('Structural comparison requires the requested child and identical TRAIN, encoder, seed and numeric parameters')
                prediction=child.probabilities(search,res)
                if admission_shadow is None:child_risk=risk(task,sy,prediction)
                else:
                    child_shadow_losses=point_loss(task,sy,prediction);child_risk=statistics.mean(child_shadow_losses)
                child_prediction=prediction_identity(prediction,task,res.check);del prediction
                try:
                    decision,reason,margin=structural_decision(current_risk,child_risk,current_prediction,child_prediction)
                except ValueError:
                    self._event('MUTATION_AUDIT',**audit,child_model_sha256=child_id,observed_child_program=child.genome.to_dict(),decision='REJECTED',
                                comparison=dict(**paired_context,parent_loss=current_risk if math.isfinite(current_risk) else None,
                                                child_loss=child_risk if math.isfinite(child_risk) else None,
                                                parent_prediction_sha256=current_prediction,child_prediction_sha256=child_prediction),
                                reason='INCONSISTENT_PAIRED_SEARCH')
                    raise
                delta=current_risk-child_risk
                comparison=dict(**current._comparison_context,SEARCH=search_identity,metric='MSE' if task=='regression' else 'log-loss',
                                parameters=parameters,parent_loss=current_risk,child_loss=child_risk,loss_reduction=delta,
                                parent_context=paired_context['parent'],child_context=paired_context['child'],
                                relative_loss_reduction=relative_loss_reduction(current_risk,child_risk),minimum_improvement=margin,
                                parent_prediction_sha256=current_prediction,child_prediction_sha256=child_prediction)
                if 'shared_acquisition' in current._comparison_context:
                    comparison['shared_backend_bindings']=[digest(ctx['shared_acquisition']) for ctx in
                        (current._comparison_context,child._comparison_context)]
                if admission_shadow is not None:
                    comparison['admission_shadow']=admission_shadow.assess(current_shadow_losses,child_shadow_losses,changed=None,
                        context=dict(generation=generation,parent_model_sha256=parent,child_model_sha256=child_id,
                                     SEARCH_identity_sha256=digest(search_identity),
                                     parent_prediction_sha256=current_prediction,child_prediction_sha256=child_prediction))
                self._event('MUTATION_AUDIT',**audit,child_model_sha256=child_id,comparison=comparison,
                            observed_child_program=child.genome.to_dict(),decision=decision,reason=reason)
                self._event('MUTATION',generation=generation,parent_sha256=parent,child_sha256=child_id,child_program=child_program,
                            parent_SEARCH=current_risk,child_SEARCH=child_risk,decision=decision,seconds=time.perf_counter()-tick)
                # The recorded transition owns recovery before fallible observer
                # work. An owning-resource stop cannot undo an existing ACCEPT.
                if decision=='ACCEPT':retain_anchor(child,child_risk)
                if introspection is not None:introspection.decision(current,child,decision,reason,current_risk,child_risk)
                if decision=='ACCEPT':
                    current=child;current_risk=child_risk;current_prediction=child_prediction
                    if admission_shadow is not None:current_shadow_losses=child_shadow_losses
            if introspection is not None:
                introspection.freeze(current,structural_stop)
                self.last_attempt_['experimental_introspection']=introspection.receipt()
            self.last_attempt_['structural_stop_reason']=structural_stop
            return current,current_risk,current_prediction,structural_stop

        import copy as _branch_copy
        branch_results=[];branch_introspection={}
        original_introspection=getattr(self,'_research_introspection',None)
        for branch_number,branch_family in enumerate(branch_names):
            branch_parent=screen[branch_family]
            recorder=getattr(original_introspection,'observer',None)
            memo={id(recorder):recorder} if recorder is not None else {}
            observer=original_introspection if len(branch_names)==1 else _branch_copy.deepcopy(original_introspection,memo)
            if len(branch_names)>1:self._event('TEMPORARY_PARENT_BRANCH_STARTED',family=branch_family,branch=branch_number,maximum_mutation_attempts=controls['branch_mutations'])
            result=evolve(branch_parent,losses[branch_family],screen_predictions.get(branch_family),branch_family,observer)
            branch_results.append((branch_family,*result))
            branch_introspection[branch_family]=observer
            if len(branch_names)>1:self._event('TEMPORARY_PARENT_BRANCH_COMPLETED',family=branch_family,branch=branch_number,model_sha256=digest(result[0].packet()),SEARCH=result[1],stop_reason=result[3],introspection=observer.receipt() if observer is not None else None)
        family,current,current_risk,current_prediction,structural_stop=min(branch_results,key=lambda row:(row[2],row[0]))
        shadow_losses.clear()
        self.last_attempt_['structural_stop_reason']=structural_stop
        if len(branch_names)>1:
            selected_observer=branch_introspection[family]
            if selected_observer is not None:
                if hasattr(original_introspection,'adopt_selected_branch'):
                    original_introspection.adopt_selected_branch(selected_observer,family=family,parent_sha256=digest(current.packet()))
                    selected_observer=original_introspection
                self._research_introspection=selected_observer
                self.last_attempt_['experimental_introspection']=selected_observer.receipt()
            retain_anchor(current,current_risk)
            self._event('SINGLE_FINAL_PARENT_SELECTED',family=family,model_sha256=digest(current.packet()),SEARCH=current_risk,branches=len(branch_results),ensemble=False)
        frozen=current.genome;self._event('PROGRAM_FROZEN',genome_sha256=digest(frozen.to_dict()))
        self._research_structural_before_numeric=current
        reuse_required=getattr(getattr(self,'_research_introspection',None),'requires_terminal_reuse',None)
        if reuse_required is not None and reuse_required(current):self._require_terminal_reuse=True
        try:
            current,current_risk,full_refit_retained=self._complete_program(current,current_risk,
                family=family,train=train,ty=ty,search=search,sy=sy,raw=refit_source,targets=refit_targets,
                hp=hp,plan=plan,trials=trials,res=res,acquire=completed_acquire,retain_anchor=retain_anchor)
        finally:self.__dict__.pop('_require_terminal_reuse',None)
        validator=getattr(getattr(self,'_research_introspection',None),'validate_final_completion',None)
        if validator is not None:validator(self._research_structural_before_numeric,current)
        self.model_=current;self.classes_=classes;self.task_=task;self.last_attempt_['bin_cache']=prepared.report();self.last_attempt_['prepared_input_cache']=prepared_inputs.report();prepared_inputs.clear();self._event('BIN_PREPARATION_CACHE',**prepared.report());prepared.clear()
        final_role={}if terminal_source is None else dict(eligible_refit_rows=len(refit_source),excluded_diagnostic_rows=len(raw)-len(refit_source))
        if self.last_attempt_['native_fits']==0 and self.last_attempt_.get('completed_acquisition_origins'):
            final_role['reused_selected_model_sha256']=digest(current.packet())
            final_role['reused_origins_sha256']=digest(self.last_attempt_['completed_acquisition_origins'])
        self._event('FINAL_MODEL',input_rows=len(raw),selection_TRAIN_rows=len(train),SEARCH_rows=len(search),final_fit_source_rows=len(refit_source) if full_refit_retained else len(train),refit_full=full_refit_retained,SEARCH_primary_before_refit=current_risk,selection_metric_is_independent=False,nominal_columns=sum(column['kind']=='categorical'for column in current.encoder.columns),source_storage_bytes=raw.storage_bytes,all_rows_accounted=True,**final_role)
        self.n_features_in_=raw.width;self.best_family_=family;self.best_params_=asdict(current.params)
        self.last_attempt_['receipt_verification']=verify_receipts(self.last_attempt_['events'])
        self.last_attempt_['resource_usage']=dict(baseline_RSS_bytes=res.base_rss,sampled_peak_RSS_bytes=res.peak_rss,baseline_private_commit_bytes=res.base_commit,sampled_peak_private_commit_bytes=res.peak_commit)
        self.last_attempt_['scope']='PRIVATE_EXPERIMENTAL_NOT_PUBLISHED_2_0_OR_GENERAL_UTILITY_QUALIFICATION';cache.clear();gc.collect()
    def _complete_program(self,current,current_risk,*,family,train,ty,search,sy,raw,targets,hp,plan,trials,res,acquire,retain_anchor,preview=False):
        """One numerical/refit implementation for ordinary and opt-in review.

        Preview completions have their own local program freeze and receipt
        namespace. They do not replace the ordinary global structural freeze,
        checkpoints, retained TRAIN anchor or selected model.
        """
        saved={key:self.__dict__.get(key) for key in ('_research_selected_before_refit','_research_refit_candidate')}
        present=set(self.__dict__)&set(saved)
        if preview:
            if getattr(self,'_diagnostic_pipeline_preview',False):raise ValueError('No recursive terminal review')
            self._diagnostic_pipeline_preview=True
        try:
            task=current.task
            frozen=current.genome
            if preview:self._event('PROGRAM_FROZEN',genome_sha256=digest(frozen.to_dict()))
            receipt_limited_maximum=None
            if (self.operators=='auto'and family=='bag'and self.use_optuna and trials>0
                    and not preview and not getattr(self,'_require_terminal_reuse',False)
                    and 'n_estimators'not in(self.capacity or {})):
                from .family_contracts import numeric_receipt_capacity
                receipt_limited_maximum,receipt_capacity=numeric_receipt_capacity(
                    sequence=self._ledger.sequence,trials=trials,refit=self.refit_full,
                    guard=bool(getattr(self,'_research_refit_guard',False)),
                    baseline_estimators=current.params.n_estimators,
                    minimum_estimators=hp.n_estimators,
                    resource_maximum=plan['numeric_capacity']['maximum_estimators'])
                # The RESOURCE_PLAN receipt already owns plan. Record the new
                # intersection separately rather than mutating that hashed dict.
                self.last_attempt_['numeric_receipt_capacity']=receipt_capacity
                if receipt_limited_maximum<hp.n_estimators:
                    raise OperationReservationExceeded('Automatic Bag numerical domain exhausted before Study.ask; TRAIN parent retained',owner=res)
            def refresh_automatic_time(remaining_trials):
                if self.time_budget!='auto' or preview:return
                from .resource_plan import finalization_time_forecast
                history=list(self.last_attempt_['events'])
                origin=getattr(current,'_completed_origin',None)
                if (origin is not None and origin.get('program')==frozen.to_dict()
                        and origin.get('model_sha256')==digest(current.packet())):
                    history.extend(origin['events'])
                forecast=finalization_time_forecast(history,digest(frozen.to_dict()),family,
                    len(train),len(raw),current.models[0].n_classes if task=='multiclass' else 1,
                    plan['numeric_capacity']['maximum_estimators'],remaining_trials,self.refit_full,
                    time.monotonic()-res.started,res.deadline-res.started)
                if forecast is not None and forecast['seconds']>res.deadline-res.started:
                    self._event('AUTOMATIC_FINALIZATION_TIME',**forecast)
                    res.configure_time(forecast['seconds'])
            refresh_automatic_time(trials if self.use_optuna else 0)
            numeric_baseline_risk=current_risk;numeric_baseline_parameters=asdict(current.params)
            self._event('NUMERIC_BASELINE',program=frozen.to_dict(),parameters=numeric_baseline_parameters,SEARCH=current_risk,enabled=self.use_optuna)
            if self.use_optuna:
                import optuna
                from .logging_scope import optuna_messages
                maximum_estimators=plan['numeric_capacity']['maximum_estimators']
                if receipt_limited_maximum is not None:maximum_estimators=receipt_limited_maximum
                with optuna_messages(self.verbosity):
                    study=optuna.create_study(direction='minimize',sampler=optuna.samplers.TPESampler(seed=self.random_state,n_startup_trials=2))
                for trial_index in range(trials):
                    res.check();trial=study.ask();self.last_attempt_['Optuna_trials']+=1
                    self._event('OPTUNA_ASK',number=trial.number,genome_sha256=digest(frozen.to_dict()))
                    p=replace(hp,l2=trial.suggest_float('l2',.1,10.,log=True),min_samples_leaf=trial.suggest_int('min_samples_leaf',2,8))
                    if maximum_estimators>hp.n_estimators:p=replace(p,n_estimators=trial.suggest_int('n_estimators',hp.n_estimators,maximum_estimators))
                    child=acquire(family,train,ty,frozen,p,'NUMERIC',self.random_state);value=risk(task,sy,child.probabilities(search,res));study.tell(trial,value)
                    self._event('OPTUNA_COMPLETE',number=trial.number,SEARCH=value,parameters=asdict(p))
                    # Publish the scored trial before checkpointing its retained
                    # weights; checkpoint workspace exhaustion remains recoverable.
                    if value<current_risk:current=child;current_risk=value;retain_anchor(current,current_risk)
                    refresh_automatic_time(trials-trial_index-1)
            self._event('NUMERIC_SELECTION',baseline_parameters=numeric_baseline_parameters,retained_parameters=asdict(current.params),baseline_SEARCH=numeric_baseline_risk,retained_SEARCH=current_risk,reason='NO_TRIALS_EXECUTED'if self.use_optuna and not self.last_attempt_['Optuna_trials']else'OPTUNA_COMPLETED_NO_IMPROVEMENT_PREVIOUS_CONFIGURATION_RETAINED'if self.use_optuna and current_risk>=numeric_baseline_risk else'OPTUNA_IMPROVED'if self.use_optuna else'EXPLICITLY_DISABLED')
            self._research_selected_before_refit=current
            full_refit_retained=self.refit_full
            if self.refit_full:
                candidate=acquire(family,raw,targets,frozen,current.params,'REFIT_FULL',self.random_state)
                if getattr(self,'_research_refit_guard',False):
                    # The prospective recorder needs both genuine weight states,
                    # including the candidate discarded by KEEP_TRAIN. Keep the
                    # existing object, without training/copying it a second time.
                    self._research_refit_candidate=candidate
                    from .refit_safety import choose
                    current,evidence=choose(current,candidate,raw,targets,res)
                    self._event('REFIT_COMPARISON',**evidence)
                    full_refit_retained=evidence['decision']=='USE_REFIT'
                else:current=candidate
            return current,current_risk,full_refit_retained
        finally:
            if preview:
                self.__dict__.pop('_diagnostic_pipeline_preview',None)
                for key in saved:
                    if key in present:self.__dict__[key]=saved[key]
                    else:self.__dict__.pop(key,None)

    def _blocks(self,X,*,source=None,resources=None):
        if not hasattr(self,'model_'):raise RuntimeError('Not fitted')
        res=self._resources()if resources is None else resources
        source=Input(X)if source is None else source
        k=len(self.classes_) if self.task_!='regression' else 1
        schema=self.model_.encoder
        if schema.names is None:
            if source.names is not None:raise ValueError('Positional TRAIN requires positional prediction')
            ordered=schema.columns
        else:
            if source.names is None or set(source.names)!=set(schema.names):raise ValueError('Feature schema mismatch')
            columns=dict(zip(schema.names,schema.columns));ordered=[columns[name] for name in source.names]
        if len(ordered)!=source.width:raise ValueError('Feature count mismatch')
        # Infer representations from the fitted schema,never refit vocabularies
        # from query dtypes. Preserve typed numeric nominal IDs through Table.
        source.fitted_kinds=tuple(column['kind'] for column in ordered)
        if self.time_budget=='auto':res.configure_time(inference_seconds(source.n,source.width,sum(len(m.trees) for m in self.model_.models),self.model_.params.max_depth))
        member_rows=len(self.model_.models)*(40*k+64 if self.task_=='multiclass' else 40)
        batch=max(1,min(16384,res.bytes_limit//max(1,(source.width*32+member_rows+k*128+256)*4)))
        for start in range(0,source.n,batch):
            raw=Table.read(source,res,start,min(source.n,start+batch));yield self.model_.probabilities(raw,res)
    def predict(self,X):
        if not hasattr(self,'model_'):raise RuntimeError('Not fitted')
        import numpy as np
        from .prediction_output import prediction_array
        source=Input(X);n=source.n;res=self._resources()
        res.reserve(n*40+len(self.classes_)*64,'Returned prediction array and class dtype')
        dtype=np.float64 if self.task_=='regression' else prediction_array(self.classes_).dtype
        result=np.empty(n,dtype=dtype);offset=0
        for values in self._blocks(X,source=source,resources=res):
            res.check();stop=offset+len(values)
            if stop>n:raise ValueError('Unexpected prediction row count')
            if self.task_=='regression':result[offset:stop]=values
            elif self.task_=='binary':result[offset:stop]=[self.classes_[int(p>=.5)] for p in values]
            else:result[offset:stop]=[self.classes_[max(range(len(p)),key=p.__getitem__)] for p in values]
            offset=stop
        if offset!=n:raise ValueError('Incomplete prediction rows')
        if self.task_=='regression' and not np.isfinite(result).all():raise ValueError('Finite regression predictions required')
        res.check()
        return result
    def predict_proba(self,X):
        if not hasattr(self,'model_'):raise RuntimeError('Not fitted')
        if self.task_=='regression':raise AttributeError('Regression has no class probabilities')
        import numpy as np
        from .prediction_output import probability_array
        source=Input(X);n=source.n;k=len(self.classes_);res=self._resources();res.reserve(n*(k*40+64),'Returned probability array and bounded validation')
        result=np.empty((n,k),dtype=np.float64);offset=0
        for values in self._blocks(X,source=source,resources=res):
            res.check();stop=offset+len(values)
            if stop>n:raise ValueError('Unexpected probability row count')
            result[offset:stop]=[[1-p,p] for p in values] if self.task_=='binary' else values
            offset=stop
        if offset!=n:raise ValueError('Incomplete probability rows')
        return probability_array(result,k,n_samples=n,check=res.check)
    def available_variants(self):
        from .scalable_variants import describe
        return describe(self)
    def _variant_view(self,variant):
        from .scalable_variants import view
        return view(self,variant)
    def save(self,path,*,variant='all'):
        from .scalable_variants import save_bundle
        path=local_artifact_path(path)
        result=save_bundle(self,path,variant)
        if result is not None:return result
        return self._save_single(path)
    def _save_single(self,path):
        path=local_artifact_path(path)
        if not hasattr(self,'model_'):raise RuntimeError('Not fitted')
        if type(self.model_)is not Family:raise ValueError('This executable family needs its own faithful persistence format')
        res=self._serialization_resources('Model snapshot')
        chained=bool(self.report_.get('events')) and all('receipt_schema' in e for e in self.report_['events'])
        if chained:
            from .scalable_receipts import validate_recorded_selection
            verify_receipts(self.report_['events'])
            validate_recorded_selection(self.report_)
        packet=dict(schema='SCALABLE_PRIVATE_MODEL_2' if chained else 'SCALABLE_PRIVATE_MODEL_1',model=self.model_.packet(),classes=self.classes_,report=self.report_)
        from .scalable_receipts import validate_selected_parameters
        validate_selected_parameters(self.report_,packet['model'])
        from .refit_safety import validate_selected_weights
        validate_selected_weights(self.report_,packet['model'])
        if chained:packet['receipt_sha256']=digest(self.report_);packet['evidence']=dict(diagnostic_profiles=getattr(self,'diagnostic_profiles_',{}))
        if chained:
            packet['schema']='SCALABLE_PRIVATE_MODEL_4' if self.report_.get('status')=='VALID_PARENT_RETAINED' else 'SCALABLE_PRIVATE_MODEL_3'
            packet['constructor']=self._constructor_state()
            packet['constructor_sha256']=digest(packet['constructor'])
        raw=json.dumps(packet,sort_keys=True,allow_nan=False)
        res.reserve(len(raw.encode())*4,'Serialized model');atomic_text(Path(path),raw+'\n');return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    def _serialization_resources(self,description,*,families=None):
        res=self._resources()
        families=list({id(f):f for f in (families or [self.model_])}.values())
        members=[m for family in families for m in family.models]
        nodes=sum(len(tree.nodes) for model in members for tree in model.trees)
        cuts=sum(len(c) for model in members for c in model.binner.thresholds)
        words=sum(len(v) for family in families for c in family.encoder.columns for v in c.get('vocabulary',()))
        names=sum(len(v) for family in families for v in family.encoder.names or ())
        labels=sum(len(v) for v in self.classes_ if isinstance(v,str))
        estimate=1024+nodes*4096+cuts*64+(words+names+labels)*32+len(self.report_.get('events',()))*4096
        if self.time_budget=='auto':res.configure_time(io_seconds(estimate))
        res.reserve(estimate,description+' estimated serialization workspace');return res
    def export_python(self,path,*,variant='selected',output_format='python'):
        path=local_artifact_path(path)
        if output_format not in ('python','numpy'):raise ValueError('output_format must be python or numpy')
        if variant!='selected':return self._variant_view(variant).export_python(path,output_format=output_format)
        import inspect
        if not hasattr(self,'model_'):raise RuntimeError('Not fitted')
        if type(self.model_)is not Family:raise ValueError('This executable family has no faithful standalone predictor exporter')
        res=self._serialization_resources('Standalone snapshot')
        packet=dict(model=self.model_.packet(),classes=self.classes_)
        guard_source=(_PACKAGE/'source_markers.py').read_text('utf8')
        source='# Private frozen Python inference; no training or external libraries.\nMODEL='+repr(packet)+'\n'+guard_source+'\n'+inspect.getsource(memory_snapshot)+'\n'+inspect.getsource(memory_allowance)+'\n'+inspect.getsource(available_memory)+'\n'+inspect.getsource(_standalone)+'\ndef predict(X):return _standalone(X,MODEL,False)\ndef predict_proba(X):return _standalone(X,MODEL,True)\n'
        if output_format=='numpy':
            from .prediction_output import numpy_export_source
            source=numpy_export_source(source,self.classes_,self.task_=='regression')
        res.reserve(len(source.encode())*4,'Standalone source');atomic_text(Path(path),source);return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    @classmethod
    def load(cls,path,*,sha256=None,memory_budget='auto',workdir=None):
        from .api_compat import validate_workdir,wrap_historical
        workdir=validate_workdir(workdir)
        p=local_artifact_path(path);size=regular_file_size(p);res=managed_resources(memory_budget,io_seconds(size));res.reserve(size*8,'Validated JSON model')
        limit=max(1,res.bytes_limit//8)
        raw=read_regular_bytes(p,limit)
        res.reserve(len(raw)*8,'Immutable JSON snapshot')
        actual_sha256=hashlib.sha256(raw).hexdigest()
        if sha256 is not None and actual_sha256!=sha256:raise ValueError('Changed saved model')
        packet=decode_json_bytes(raw,LoadLimits(max_bytes=limit),reserve=res.reserve)
        if type(packet) is not dict:raise ValueError('Typed model envelope must be an object')
        from .legacy_artifacts import PUBLIC_2_0_SCHEMA,restore_public_2_0
        if packet.get('schema')==PUBLIC_2_0_SCHEMA:
            if set(packet)!={'constructor','origins','schema','selected_variant','variants'} or type(packet['constructor']) is not dict or type(packet['origins']) is not dict or type(packet['selected_variant']) is not str or type(packet['variants']) is not dict or not packet['variants']:raise ValueError('Exact historical model envelope required')
            del packet,raw
            restored=restore_public_2_0(p,actual_sha256,cls.task,workdir=workdir);res.check()
            return wrap_historical(restored,cls,memory_budget)
        if packet.get('schema')=='SCALABLE_PRIVATE_VARIANTS_1':
            from .scalable_variants import restore_bundle
            return restore_bundle(cls,packet,res,limit,actual_sha256,sha256 is not None,memory_budget)
        obj=cls._restore_packet(packet,res,limit,actual_sha256,sha256 is not None,memory_budget)
        from .scalable_receipts import validate_selected_parameters
        validate_selected_parameters(obj.report_,packet['model'])
        from .refit_safety import validate_selected_weights
        validate_selected_weights(obj.report_,packet['model'])
        return obj
    @classmethod
    def _restore_packet(cls,packet,res,limit,actual_sha256,expected_checksum_supplied,memory_budget):
        required={'schema','model','classes','report'}
        if packet.get('schema') in ('SCALABLE_PRIVATE_MODEL_2','SCALABLE_PRIVATE_MODEL_3','SCALABLE_PRIVATE_MODEL_4'):required.update(('receipt_sha256','evidence'))
        if packet.get('schema') in ('SCALABLE_PRIVATE_MODEL_3','SCALABLE_PRIVATE_MODEL_4'):required.update(('constructor','constructor_sha256'))
        if set(packet)!=required or packet['schema'] not in ('SCALABLE_PRIVATE_MODEL_1','SCALABLE_PRIVATE_MODEL_2','SCALABLE_PRIVATE_MODEL_3','SCALABLE_PRIVATE_MODEL_4') or type(packet['report']) is not dict:raise ValueError('Private model schema')
        if packet['schema'] in ('SCALABLE_PRIVATE_MODEL_2','SCALABLE_PRIVATE_MODEL_3','SCALABLE_PRIVATE_MODEL_4'):
            if packet['receipt_sha256']!=digest(packet['report']):raise ValueError('Changed report identity')
            verification=verify_receipts(packet['report'].get('events'))
            report=packet['report'];events=report['events'];starts=[e for e in events if e['event']=='NATIVE_FIT_STARTED'];ends=[e for e in events if e['event']=='NATIVE_FIT_COMPLETED']
            from .scalable_receipts import validate_recorded_selection
            validate_recorded_selection(report)
            from .refit_safety import validate_report
            validate_report(report)
            if type(report.get('experimental_introspection'))is dict and report['experimental_introspection'].get('format')=='PRIVATE_TYPED_SYNTHESIS_V1':
                from .composed_research import validate_receipt
                validate_receipt(report['experimental_introspection'])
            if any(type(e['ordinal']) is not int for e in starts) or [e['ordinal'] for e in starts]!=list(range(1,len(starts)+1)):raise ValueError('Invalid native component order')
            if report.get('status')=='COMPLETED':
                if events[-1]['event']!='FINAL_MODEL':raise ValueError('Completed training requires finalization receipts')
                if not starts:
                    from .scalable_receipts import validate_reused_families
                    validate_reused_families(report,packet['model'])
            final_trial_asks=sum(e['event']=='OPTUNA_ASK' for e in events)
            # Local completions use typed preview envelopes,while the physical
            # trial counter includes their real Study.ask calls as well.
            preview_trial_asks=sum(e['event']=='PIPELINE_PREVIEW' and e['step']=='OPTUNA_ASK' for e in events)
            if len(starts)!=report.get('native_fits') or sum(e['phase']=='OOF' for e in starts)!=report.get('OOF_fits') or sum(e['reserved_scalar_trees'] for e in starts)!=report.get('scalar_trees') or final_trial_asks+preview_trial_asks!=report.get('Optuna_trials'):raise ValueError('Receipt/counter mismatch')
            if report.get('status')=='COMPLETED' and (len(starts)!=len(ends) or [e['component_key'] for e in starts]!=[e['component_key'] for e in ends] or sum(e['actual_scalar_trees'] for e in ends)!=report.get('scalar_trees')):raise ValueError('Incomplete fitted-component chain')
            evidence=packet['evidence']
            if type(evidence) is not dict or set(evidence)!={'diagnostic_profiles'} or type(evidence['diagnostic_profiles']) is not dict:raise ValueError('Separate diagnostic evidence schema')
            profiles=evidence['diagnostic_profiles'];receipts=[e for e in events if e['event']=='DIAGNOSIS']
            if set(profiles)!={e['parent_sha256'] for e in receipts} or any(digest(profiles[e['parent_sha256']])!=e['profile_sha256'] for e in receipts):raise ValueError('Changed diagnostic artifact identity')
        else:verification=dict(status='LEGACY_UNCHAINED_EXPERIMENTAL_REPORT',authority='Caller-supplied file custody only; not a verified operation chain')
        v=packet['model']
        if packet['schema']=='SCALABLE_PRIVATE_MODEL_4':
            from .parent_recovery import validate
            validate(packet['report'],v)
        elif packet['report'].get('status')=='VALID_PARENT_RETAINED':raise ValueError('Retained parent requires versioned model schema4')
        if type(v) is not dict or set(v)!={'task','family','genome','params','encoder','members'} or v['task'] not in ('binary','multiclass','regression') or v['family'] not in ('boost','bag'):raise ValueError('Exact native model fields')
        if cls.task=='classification' and v['task']=='regression' or cls.task=='regression' and v['task']!='regression':raise ValueError('Saved task is incompatible with requested facade')
        facade=MorphTreeRegressor if v['task']=='regression' else MorphTreeClassifier
        if packet['schema'] in ('SCALABLE_PRIVATE_MODEL_3','SCALABLE_PRIVATE_MODEL_4'):
            state=packet['constructor']
            if digest(state)!=packet['constructor_sha256']:raise ValueError('Changed refit configuration identity')
            if type(state) is not dict or set(state)!={'schema','parameters','checkpoint_location_reset','scope'} or state['schema'] not in ('SCALABLE_REFIT_CONFIGURATION_1','SCALABLE_REFIT_CONFIGURATION_2','SCALABLE_REFIT_CONFIGURATION_3') or type(state['parameters']) is not dict or type(state['checkpoint_location_reset']) is not bool or state['scope']!='FUTURE_REFIT_SETTINGS_AT_SNAPSHOT':raise ValueError('Exact typed refit configuration required')
            params=state['parameters']
            keys=_PARAMETERS_V1 if state['schema']=='SCALABLE_REFIT_CONFIGURATION_1' else _PARAMETERS_V2
            if set(params)!=set(keys) or params['checkpoint_dir'] not in ('auto',None):raise ValueError('Safe refit parameters required;artifact output paths cannot be restored')
            params=dict(params)
            if state['schema']=='SCALABLE_REFIT_CONFIGURATION_1':
                # Exact old contract; new constructor fields do not invalidate v1.
                if any(type(params[k]) is not int or not 0<=params[k]<=2 for k in ('n_trials','max_mutations')):raise ValueError('Invalid legacy refit configuration limits')
                params.update(n_jobs=1,mode='adaptive',operators=None)
            elif params['operators']=='auto':
                if state['schema']!='SCALABLE_REFIT_CONFIGURATION_3':raise ValueError('Automatic assembly requires explicit refit configuration v3;legacy snapshots remain ordinary')
            elif params['operators'] is not None:
                if type(params['operators']) is not list:raise ValueError('Serialized operator list required')
                params['operators']=tuple(params['operators'])
            if memory_budget!='auto':params['memory_budget']=memory_budget
            obj=facade(**params)
            recovery=dict(available=True,scope=state['scope'],checkpoint_location_reset=state['checkpoint_location_reset'],original_training_settings_inferred=False)
        else:
            obj=facade(memory_budget=memory_budget,operators=None)
            recovery=dict(available=False,scope='LEGACY_CONFIG_NOT_RECORDED_DEFAULTS_FOR_FUTURE_REFIT',original_training_settings_inferred=False)
        classes=packet['classes']
        family=_decode_family_packet(v,classes,res,limit,report=packet['report']if packet['schema']in('SCALABLE_PRIVATE_MODEL_3','SCALABLE_PRIVATE_MODEL_4')else None)
        obj.model_=family;obj.classes_=classes;obj.task_=v['task'];obj.report_=copy.deepcopy(packet['report']);obj.report_['receipt_verification']=verification
        obj.report_['constructor_recovery']=recovery
        obj.report_['file_custody']=dict(sha256=actual_sha256,expected_checksum_supplied=expected_checksum_supplied,scope='A local computed hash alone does not authenticate an author or scientific claim')
        obj.diagnostic_profiles_=copy.deepcopy(packet.get('evidence',{}).get('diagnostic_profiles',{}))
        anchor=obj.report_.get('last_verified_anchor')
        if type(anchor) is dict and 'model' in anchor:obj.report_['last_verified_anchor']={k:value for k,value in anchor.items() if k not in ('model','classes')}|dict(model_sha256=digest(anchor['model']),legacy_embedded_model_omitted_from_report_view=True)
        obj.n_features_in_=len(family.encoder.columns);obj.best_family_=v['family'];obj.best_params_=asdict(family.params);return obj
    @classmethod
    def load_checkpoint(cls,directory,*,memory_budget='auto',stage='current'):
        """Recover current or selected TRAIN state;never resume training or auto-select from EXTERNAL."""
        from .scalable_checkpoint import read_pointer
        target,record=read_pointer(directory,managed_resources(memory_budget,150),stage=stage)
        obj=cls.load(target,sha256=record['sha256'],memory_budget=memory_budget);events=obj.report_.get('events',[])
        if not events or events[0]['call_id']!=record['call_id']:raise ValueError('Checkpoint call identity mismatch')
        if record['final']:
            final=events[-1]
            if obj.report_.get('status')!='COMPLETED' or final['event']!='FINAL_MODEL' or record['source_role']!=('TRAIN_FULL' if final['refit_full'] else 'TRAIN'):raise ValueError('Checkpoint finalization/role mismatch')
        elif obj.report_.get('status')!='PRESERVED_VERIFIED_TRAIN_ANCHOR_NOT_FINAL_REFIT' or digest(obj.model_.packet())!=obj.report_.get('last_verified_anchor',{}).get('model_sha256'):raise ValueError('Checkpoint TRAIN anchor mismatch')
        obj.report_['checkpoint_recovery']=dict(**record,training_resumed=False)
        return obj
    def get_params(self,deep=True):
        params={k:getattr(self,k) for k in _PARAMETERS_V2}
        return copy.deepcopy(params) if deep else params
    def _constructor_state(self):
        params=self.get_params()
        if '_requested_random_state' in self.__dict__:params['random_state']=self._requested_random_state
        reset=params['checkpoint_dir'] not in ('auto',None)
        if reset:params['checkpoint_dir']='auto'
        # Validate executable future settings; never deserialize artifact-chosen
        # output destinations or present inferred defaults as old training facts.
        type(self)(**params)
        return dict(schema='SCALABLE_REFIT_CONFIGURATION_3',parameters=params,
                    checkpoint_location_reset=reset,scope='FUTURE_REFIT_SETTINGS_AT_SNAPSHOT')
    def set_params(self,**values):
        if not values:return self
        params=self.get_params(deep=False)
        if set(values)-set(params):raise ValueError('Unknown parameter')
        replacement=type(self)(**(params|values));self.__dict__.clear();self.__dict__.update(replacement.__dict__);return self
    def get_algorithm_program(self,*,variant='selected'):
        if variant!='selected':return self._variant_view(variant).get_algorithm_program()
        if not hasattr(self,'model_'):raise RuntimeError('Not fitted')
        from .autonomous_export import eligibility
        admission=eligibility(self)
        return dict(schema='SCALABLE_EVOLVED_PROGRAM_1',task=self.task_,family=self.model_.family,genome=self.model_.genome.to_dict(),frozen_before_numeric=admission['frozen_before_numeric'],nominal_split='ONE_CATEGORY_VS_REST',training_program_export=admission['supported'],training_source_supported=admission['source_supported'],training_qualified=admission['training_qualified'],training_qualification=admission['qualification'],training_qualification_scope=admission['qualification_scope'],training_export_scope='FROZEN_FAMILY_NOT_END_TO_END_SEARCH',training_export_block_reason=admission['reason'])
    def get_recipe(self,*,variant='selected'):
        if variant!='selected':return self._variant_view(variant).get_recipe()
        return dict(program=self.get_algorithm_program(),parameters=asdict(self.model_.params),preprocessing=copy.deepcopy(self.model_.encoder.state()),classes=list(self.classes_),role='FITTED_MODEL_RECIPE_NOT_AN_EXPORTED_TRAINING_PROCEDURE')
    def get_program_descriptor(self,*,variant='selected'):
        """Versioned native-program sidecar;does not rewrite old model formats."""
        if variant!='selected':return self._variant_view(variant).get_program_descriptor()
        if not hasattr(self,'model_'):raise RuntimeError('Not fitted')
        if type(self.model_)is not Family:raise ValueError('This executable geometry needs its own faithful program descriptor')
        from .program_schema import describe
        return describe(dict(task=self.task_,family=self.model_.family,genome=self.model_.genome.to_dict(),
            parameters=asdict(self.model_.params),seed=self.report_.get('effective_seed',self.random_state)))
    def get_mutation_history(self):
        if not hasattr(self,'model_'):raise RuntimeError('Not fitted')
        from .product_quality import MutationHistory
        result=MutationHistory();seen=set();events=self.report_.get('events',[])
        multiple=any(e['event']=='SINGLE_FINAL_PARENT_SELECTED' for e in events)
        branch_context={};active_branch=None
        selected_family=next((e['family'] for e in events if e['event']=='SINGLE_FINAL_PARENT_SELECTED'),None)
        if multiple:
            for e in events:
                if e['event']=='TEMPORARY_PARENT_BRANCH_STARTED':active_branch=(e['branch'],e['family'])
                elif e['event']=='TEMPORARY_PARENT_BRANCH_COMPLETED':active_branch=None
                elif active_branch is not None:branch_context[e.get('sequence')]=active_branch
        def history_key(e):return (e['generation'],e.get('parent_model_sha256',e.get('parent_sha256'))) if multiple else e['generation']
        evidence={history_key(e):e for e in events if e['event'] in ('MUTATION_EVIDENCE','MUTATION_AUDIT')}
        from .product_quality import mutation_lineage
        for e,parent_depth,retained,retained_depth in mutation_lineage(events):
            value=copy.deepcopy(e);value['parent_genealogical_depth']=parent_depth
            value['retained_sha256']=retained;value['retained_genealogical_depth']=retained_depth
            entry=evidence.get(history_key(e),{});seen.add(history_key(e))
            value['structural_evidence']=copy.deepcopy(entry) if entry else None
            value['evidence_scope']='RECORDED_PAIRED_SEARCH' if entry.get('event')=='MUTATION_AUDIT' else 'RECORDED_FULL_PROGRAM_DIFF' if entry else 'HISTORICAL_FULL_PARENT_PROGRAM_NOT_RECORDED'
            for key in ('operator','requested_change','classification','reason','changed_genes','numeric_changes','executable_changes','inactive_changes'):value[key]=copy.deepcopy(entry.get(key))
            result.append(value)
        for e in events:
            if e['event'] in ('MUTATION_NO_OP','MUTATION_AUDIT') and history_key(e) not in seen:
                value=copy.deepcopy(e);value.setdefault('decision','NO_OP');value.setdefault('classification','NO_OP');result.append(value)
        if multiple:
            for row in result:
                context=branch_context.get(row.get('sequence'))
                if context is not None:
                    row['temporary_parent_branch'],row['temporary_parent_family']=context
                    row['belongs_to_final_branch']=context[1]==selected_family
            result.sort(key=lambda e:e.get('sequence',e['generation']))
        else:result.sort(key=lambda e:e['generation'])
        return result
    def report(self):
        if not hasattr(self,'model_'):raise RuntimeError('Not fitted')
        from .scalable_variants import active_metadata
        result=copy.deepcopy(self.report_);result['variant_selection']=active_metadata(self)
        result['trace_scope']='Original fit history and costs; active variant source role is stated separately'
        return result
    def get_search_report(self):return ProductView.get_search_report(self)
    def get_introspection_report(self):
        adapter=getattr(self,'_research_introspection',None)
        if adapter is not None:return adapter.report()
        metadata=getattr(self,'report_',{}).get('experimental_introspection')
        if metadata is not None:
            if type(metadata)is dict and metadata.get('format')=='PRIVATE_TYPED_SYNTHESIS_V1':
                from .composed_research import validate_receipt
            else:
                from .experimental_introspection import validate_receipt
            validate_receipt(metadata)
            return copy.deepcopy(metadata)
        return dict(status='EXPERIMENTAL_INTROSPECTION_NOT_ATTACHED',historical_policy_unchanged=True)
    def cost_report(self):
        if not hasattr(self,'model_'):raise RuntimeError('Not fitted')
        # Read-only aggregation needs no independent copy of the full genealogy.
        # Every mutable item returned below is newly built or explicitly copied.
        report=self.report_
        native={}
        for event in report.get('events',()):
            if event['event']=='NATIVE_FIT_COMPLETED':
                phase=event['phase'];native[phase]=native.get(phase,0.)+event['seconds']
        return dict(scope='RECORDED_FIT_COST_NOT_NEW_MEASUREMENT',
                    native_fits=report.get('native_fits'),OOF_fits=report.get('OOF_fits'),
                    Optuna_trials=report.get('Optuna_trials'),
                    scalar_tree_reservations=report.get('scalar_trees'),
                    completed_scalar_trees=sum(e['actual_scalar_trees'] for e in report.get('events',()) if e['event']=='NATIVE_FIT_COMPLETED'),
                    total_fit_seconds=report.get('seconds'),native_fit_seconds_by_phase=native,
                    observed_resources=copy.deepcopy(report.get('resource_usage',{})),
                    native_time_scope='Native fit intervals only;OOF included. Excludes preprocessing,diagnosis bookkeeping,Optuna overhead and persistence;not a complete disjoint wall-time partition.',
                    new_training_from_this_query=0)
    def save_recipe(self,path,*,variant='selected'):
        path=local_artifact_path(path)
        if not hasattr(self,'model_'):raise RuntimeError('Not fitted')
        if variant!='selected':return self._variant_view(variant).save_recipe(path)
        res=self._serialization_resources('Recipe snapshot')
        raw=json.dumps(self.get_recipe(),sort_keys=True,allow_nan=False)+'\n'
        res.reserve(len(raw.encode('utf8'))*4,'Serialized recipe')
        atomic_text(Path(path),raw)
        return hashlib.sha256(raw.encode('utf8')).hexdigest()
    def export_standalone(self,path,*,variant='selected',output_format='python'):
        """Export the fitted dependency-free predictor; this does not export training."""
        return self.export_python(path,variant=variant,output_format=output_format)
    def export_training_fragment(self,path):
        """Export the frozen family trainer, distinct from fitted inference.

        train_encoded requires explicit TRAIN identity. This fragment does not
        rerun family screening, OOF, evolution or numerical selection.
        """
        from .training_fragment import export_algorithm
        return export_algorithm(self,local_artifact_path(path))
    def export_algorithm(self,path,*,return_format='result'):
        """Private autonomous frozen trainer;qualification stated in ExportResult."""
        from .autonomous_export import export
        return export(self,path,return_format=return_format)
    @property
    def stop_reason_(self):
        if not hasattr(self,'model_'):raise AttributeError('stop_reason_ requires a fitted model')
        report=self.report_
        if 'stop_reason' in report:return report['stop_reason']
        if report.get('status')=='COMPLETED':return report.get('structural_stop_reason')or'PLANNED_SEARCH_COMPLETE'
        if report.get('status')=='VALID_PARENT_RETAINED':return report.get('structural_stop_reason','LOCAL_RESOURCE_STOP_PARENT_RETAINED')
        if report.get('status')=='PRESERVED_VERIFIED_TRAIN_ANCHOR_NOT_FINAL_REFIT':return 'PRESERVED_VERIFIED_TRAIN_ANCHOR_NOT_FINAL_REFIT'
        return 'LEGACY_STOP_REASON_NOT_RECORDED'
    @property
    def feature_names_in_(self):
        if not hasattr(self,'model_'):raise AttributeError('feature_names_in_ requires a fitted model')
        names=self.model_.encoder.names
        return list(names) if names is not None else None
    def _score(self,X,y):
        self._ordinary_context_guard()
        if controlled_source(y):raise ValueError('Controlled sources cannot use ordinary scoring')
        if isinstance(y,(str,bytes,dict)) or getattr(y,'ndim',1)!=1 or not hasattr(y,'__len__'):
            raise ValueError('score requires nonempty aligned scalar targets')
        prediction=self.predict(X);n=len(prediction)
        if not n or len(y)!=n:raise ValueError('score requires nonempty aligned scalar targets')
        res=self._resources()
        if self.time_budget=='auto':res.configure_time(inference_seconds(n,1,0,0))
        regression=self.task=='regression'
        if regression:res.reserve(n*8,'Compact scoring targets');targets=array('d')
        correct=0;count=0
        for raw in y:
            if count%4096==0:res.check()
            if count>=n:raise ValueError('Score target iterator/length mismatch')
            value=scalar(raw) if regression else label_scalar(raw)
            if value is None:raise ValueError('Missing score targets are unsupported')
            if regression:
                if type(value) not in (int,float):raise ValueError('Regression score requires finite numeric targets')
                targets.append(value)
            else:
                predicted=prediction[count]
                correct+=value==(predicted.item() if hasattr(predicted,'item') else predicted)
            count+=1
        if count!=n:raise ValueError('Score target iterator/length mismatch')
        if not regression:return correct/n
        def residuals():
            for index,(target,predicted) in enumerate(zip(targets,prediction)):
                if index%4096==0:res.check()
                value=target-predicted.item()
                if not math.isfinite(value):raise ArithmeticError('Regression residual outside floating-point range')
                yield value
        error_scale=max(map(abs,residuals()),default=0.)
        if error_scale==0:return 1.
        if all(value==targets[0] for value in targets):return 0.
        mean=math.fsum(value/n for value in targets)
        def centered():
            for index,value in enumerate(targets):
                if index%4096==0:res.check()
                difference=value-mean
                if not math.isfinite(difference):raise ArithmeticError('Regression spread outside floating-point range')
                yield difference
        spread_scale=max(map(abs,centered()),default=0.)
        if spread_scale==0:return 0.
        error=error_scale*math.sqrt(math.fsum((value/error_scale)**2 for value in residuals())/n)
        spread=spread_scale*math.sqrt(math.fsum((value/spread_scale)**2 for value in centered())/n)
        ratio=error/spread;result=1-ratio*ratio
        if not math.isfinite(result):raise ArithmeticError('R2 outside floating-point range')
        return result
    def get_diagnostics(self):
        if not hasattr(self,'model_'):raise RuntimeError('Not fitted')
        return copy.deepcopy(getattr(self,'diagnostic_profiles_',{}))


class MorphTreeClassifier(_Scalable):
    task='classification'
    _estimator_type='classifier'
    def score(self,X,y):return self._score(X,y)
class MorphTreeRegressor(_Scalable):
    task='regression'
    _estimator_type='regressor'
    def score(self,X,y):return self._score(X,y)
    @property
    def predict_proba(self):raise AttributeError('Regression has no class probabilities')


def _standalone(X,packet,probabilities):
    import bisect,json,math,sys
    from numbers import Real
    if controlled_source(X):raise ValueError('Controlled sources cannot use ordinary standalone inference')
    model=packet['model'];schema=model['encoder'];classes=packet['classes'];task=model['task'];columns=schema['columns'];named=hasattr(X,'columns') and hasattr(X,'itertuples')
    names=list(X.columns) if named else None
    if schema['names'] is not None:
        if names is None or len(names)!=len(columns) or set(names)!=set(schema['names']):raise ValueError('Feature schema mismatch')
        positions={name:i for i,name in enumerate(names)};order=[positions[n] for n in schema['names']]
    else:
        if names is not None:raise ValueError('Positional TRAIN schema')
        order=list(range(len(columns)))
    if not len(X):raise ValueError('Nonempty inference input')
    allowance=memory_allowance('auto',memory_snapshot(available_memory())['effective_available_bytes'])
    if len(X)*(len(classes)*40+64 if probabilities else 40)>allowance:raise MemoryError('Standalone returned-result estimate exceeds currently available memory allowance')
    if probabilities and task=='regression':raise AttributeError('Regression has no probabilities')
    rows=X.itertuples(index=False,name=None) if named else iter(X)
    def category_key(v):
        if not isinstance(v,str):
            if type(v) is int:v=v if abs(v)>2**53 else float(v)
            else:
                v=float(v)
                if abs(v)>2**53 and v.is_integer():v=int(v)
            if v==0:v=0.0
        return json.dumps(['s' if isinstance(v,str) else 'n',v],ensure_ascii=False,allow_nan=False,separators=(',',':'))
    lookups={j:{category_key(json.loads(v)[1]):i+1 for i,v in enumerate(c['vocabulary'])} for j,c in enumerate(columns) if c['kind']=='categorical'}
    def sigmoid(v):
        if v>=0:return 1/(1+math.exp(-min(v,745.)))
        z=math.exp(max(v,-745.));return z/(1+z)
    out=[]
    for row in rows:
        if len(row)!=len(columns):raise ValueError('Feature count mismatch')
        values=[]
        for j,c in enumerate(columns):
            v=row[order[j]]
            if isinstance(v,str) and len(v)*32+512>allowance:raise MemoryError('Standalone scalar/key workspace exceeds available allowance')
            if type(v).__module__.split('.')[0]=='numpy' and hasattr(v,'item'):v=v.item()
            missing=v is None or (sys.modules.get('pandas') is not None and v is getattr(sys.modules['pandas'],'NA',None)) or isinstance(v,Real) and math.isnan(float(v))
            if not missing and not(isinstance(v,str) or isinstance(v,Real) and math.isfinite(float(v))):raise ValueError('Invalid scalar')
            if c['kind']=='numeric':
                if isinstance(v,str):raise ValueError('String in numeric feature')
                values.append(math.nan if missing else float(v))
            else:
                k=len(c['vocabulary']);key=None if missing else category_key(v)
                values.append(k+1 if missing else lookups[j].get(key,k+2))
        predictions=[]
        for member in model['members']:
            bins=[int(v) if j in lookups else 0 if math.isnan(v) else bisect.bisect_right(member['binner']['thresholds'][j],v)+1 for j,v in enumerate(values)]
            raw=list(member['base_score']) if task=='multiclass' else member['base_score']
            for index,(tree,step) in enumerate(zip(member['trees'],member['steps'])):
                nodes=tree['nodes'];node=nodes[0]
                for _ in range(len(nodes)+1):
                    if node['is_leaf']:break
                    j=node['feature'];b=bins[j];left=(b==node['threshold_bin']) if j in lookups else node['missing_left'] if b==0 else b<=node['threshold_bin'];node=nodes[node['left'] if left else node['right']]
                else:raise ValueError('Cyclic model')
                if task=='multiclass':
                    raw[index%len(classes)]+=step*node['value']
                    if index%len(classes)==len(classes)-1:
                        mean=math.fsum(raw)/len(raw);raw=[v-mean for v in raw]
                else:raw+=step*node['value']
            if task=='multiclass':
                weights=[math.exp(v-max(raw)) for v in raw];total=math.fsum(weights);predictions.append([v/total for v in weights])
            else:predictions.append(raw if task=='regression' else sigmoid(raw))
        if task=='multiclass':p=[math.fsum(v[j] for v in predictions)/len(predictions) for j in range(len(classes))]
        else:p=math.fsum(predictions)/len(predictions)
        if probabilities:out.append([1-p,p] if task=='binary' else p)
        elif task=='regression':out.append(p)
        else:out.append(classes[int(p>=.5)] if task=='binary' else classes[max(range(len(p)),key=p.__getitem__)])
    return out
