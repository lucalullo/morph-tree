"""Opt-in collection-block P8 hypothesis,not a qualified utility predictor.

No learner,default,split gain,SEARCH threshold or training-export primitive is
changed. Known shared collection codes are metadata,never predictor features.
"""
from collections import Counter,defaultdict
from contextlib import contextmanager
import copy,math
from numbers import Integral
from unittest.mock import patch
from .experimental_frontier import FrontierEvidenceIntrospection,FrontierFixedOrderIntrospection
from . import experimental_target_evidence as target

POLICY='PRIVATE_BLOCK_CONDITIONAL_FRONTIER_1'
TARGET_POLICY='PRIVATE_WITHIN_BLOCK_TARGET_CONTRAST_1'
FOLD_POLICY='X_ONLY_COLLECTION_CODE_TWO_FOLDS_1'
PROOF='PROVED_NO_ROOT_SUPPORT_REFIT_EQUIVALENCE'


def block_folds(blocks,seed):
    """Two whole-code folds,balanced by X-only counts;no outcome stratification."""
    if type(seed)is not int or not blocks or any(type(v)is not str or not v for v in blocks):
        raise ValueError('Typed frozen collection codes/seed required')
    groups=defaultdict(list)
    for i,b in enumerate(blocks):groups[b].append(i)
    if len(groups)<2:return None
    order=sorted(groups,key=lambda b:target._digest([FOLD_POLICY,seed,b]))
    held=[[],[]]
    for b in order:
        j=min(range(2),key=lambda j:(len(held[j]),j));held[j].extend(groups[b])
    return [sorted(v)for v in held]


def block_target_certificate(geometry,y,task,contract):
    """Same fixed max statistic,permuting only inside declared collection codes.

    Validity is conditional on the stated within-code exchangeability null.
    No claim of independent patients,dates,sources or future refit benefit.
    """
    base=dict(schema=TARGET_POLICY,task=task,geometry_sha256=target._digest(geometry),
        target_sha256=target._digest(list(y)),alpha=target.ALPHA,permutations=target.PERMUTATIONS,
        seed=target.SEED,expected_gain=None,future_risk=None,
        assumptions='Conditional invariance under permutations within predeclared collection codes;not a proof of independence or future stability',
        scope='Within-code target association of fixed X contrasts;not conditional interaction,OOF utility or a future benefit forecast')
    def unknown(reason):return dict(base,status='UNKNOWN',reason=reason,p_value=None,supported=False)
    if not isinstance(contract,dict)or contract.get('role')!='TRAIN':return unknown('TRAIN_ONLY_BLOCK_CONTRACT_REQUIRED')
    ids=contract.get('unit_ids',[]);blocks=contract.get('block_ids',[]);n=geometry['rows']
    if len(ids)!=n or len(set(ids))!=n or any(type(v)is not str or not v for v in ids):return unknown('AUTHENTIC_DISTINCT_SUBJECT_ROSTER_REQUIRED')
    if len(blocks)!=n or any(type(v)is not str or not v for v in blocks):return unknown('COLLECTION_BLOCK_ROSTER_REQUIRED')
    if (contract.get('roster_sha256')!=target._digest(ids)or contract.get('block_roster_sha256')!=target._digest(blocks)
            or contract.get('X_sha256')!=geometry['X_sha256']):return unknown('BLOCK_UNIT_OR_X_BINDING_MISMATCH')
    if contract.get('conditional_within_block_exchangeability_assumed')is not True:return unknown('WITHIN_BLOCK_NULL_ASSUMPTION_UNRESOLVED')
    if contract.get('independent_exchangeable_original_units')is not False:return unknown('DO_NOT_REPLACE_BLOCK_DEPENDENCE_WITH_IID_ROW_CLAIM')
    basis=contract.get('basis',[])
    if not basis or any(type(v)is not dict or type(v.get('sha256'))is not str or len(v['sha256'])!=64 for v in basis):
        return unknown('DOCUMENTED_ASSUMPTION_BASIS_REQUIRED')
    if not geometry['probes']:return unknown('NO_SUPPORTED_FIXED_PROBES')
    groups=defaultdict(list)
    for i,b in enumerate(blocks):groups[b].append(i)
    if not any(len(v)>1 for v in groups.values()):return unknown('NO_WITHIN_BLOCK_PERMUTATIONS')
    np=target.np;z=target._targets(list(y),task)
    if len(z)!=n:raise ValueError('Aligned TRAIN target roster')
    rng=np.random.default_rng(target.SEED)
    orders=np.tile(np.arange(n),(target.PERMUTATIONS+1,1))
    for row in orders[1:]:
        for b in sorted(groups):
            indices=groups[b]
            if len(indices)>1:row[indices]=rng.permutation(indices)
    statistics=target.max_statistic(geometry,z,orders=orders)
    p=float(np.count_nonzero(statistics>=statistics[0])/len(statistics))
    return dict(base,status='CONDITIONAL_ASSOCIATION'if p<=target.ALPHA else'INSUFFICIENT_TARGET_EVIDENCE',
        p_value=p,observed_statistic=float(statistics[0]),supported=p<=target.ALPHA,
        block_count=len(groups),block_roster_sha256=target._digest(blocks),
        reason='Fixed199within-code permutations plus observed ordering;ties count against rejection. Unsupported evidence preserves baseline exploration.')


def support_scope(parent):
    from .backend import PythonBackend
    from .scalable_backend import ScalableBackend
    g=parent.genome;p=parent.params
    return (parent.family=='boost'and len(parent.models)==1 and type(parent.models[0].backend)in(PythonBackend,ScalableBackend)
        and p.row_fraction==1. and p.feature_fraction==1. and g.sample_policy=='uniform'and g.error_policy=='none'
        and not g.growth_program and g.growth_policy in('leafwise','depthwise','lookahead')
        and g.split_program in(('OBJECTIVE_GAIN',),('OBJECTIVE_GAIN','BALANCE','MUL')))


def root_support_certificate(parent,rows,*,parent_sha256,TRAIN_sha256):
    """Sufficient exact refit equivalence,irrespective of targets or gradients.

    If every native root partition violates minimum leaf counts,no greedy or
    lookahead root can be split. Full-row Boost then learns identical constant
    trees inductively for the same seed/parameters. Bootstrap and atomic growth
    are outside this proof. UNKNOWN never excludes a candidate.
    """
    base=dict(status='UNKNOWN',functional_equivalence=False,parent_sha256=parent_sha256,TRAIN_sha256=TRAIN_sha256,
        scope='Reference full-row Boost;same TRAIN/preprocessing/seed/numerical parameters;only ordinary growth-order/lookahead and balance-program changes',
        labels_used=False,SEARCH_used=False,future_utility=None)
    if not support_scope(parent):return dict(base,reason='PARENT_OUTSIDE_EXACT_REFERENCE_SUPPORT_PROOF')
    if not rows or not rows[0]or any(len(r)!=len(rows[0])or any(isinstance(v,bool)or not isinstance(v,Integral)or v<0 for v in r)for r in rows):
        raise ValueError('Actual rectangular nonnegative reference bin codes required')
    n=len(rows);minimum=parent.params.min_samples_leaf;nominal=parent.models[0].backend.nominal_sizes if hasattr(parent.models[0].backend,'nominal_sizes')else{}
    summaries=[]
    for j in range(len(rows[0])):
        counts=Counter(r[j]for r in rows);supported=0
        if j in nominal:
            supported=sum(min(c,n-c)>=minimum for v,c in counts.items()if v>0)
        else:
            observed=sorted(v for v in counts if v>0);prefix=0;missing=counts.get(0,0)
            directions=(True,False)if parent.genome.missing_policy=='learned'else(parent.genome.missing_policy=='left',)
            for cut in [0]+observed:
                if cut:prefix+=counts[cut]
                for left in directions:
                    size=prefix+(missing if left else 0)
                    supported+=min(size,n-size)>=minimum
        summaries.append(dict(feature=j,nominal=j in nominal,supported_root_partitions=int(supported)))
    if any(v['supported_root_partitions']for v in summaries):
        return dict(base,reason='AT_LEAST_ONE_SUPPORTED_NATIVE_ROOT_PARTITION_RETAIN_EXPLORATION',features=summaries)
    return dict(base,status=PROOF,functional_equivalence=True,features=summaries,rows=n,minimum_leaf_rows=minimum,
        X_bins_sha256=target._digest(rows),reason='Every native root split fails leaf-count support before evaluating gain;no target response can create a legal child')


class _BlocksAndSupport:
    def _bind(self,table,y,task,seed):
        from .scalable import digest
        indices=range(len(table))if table.indices is None else table.indices
        indices=list(indices)
        if any(not 0<=i<len(self.source_units)for i in indices):raise ValueError('Actual TRAIN index binding')
        ids=[self.source_units[i]for i in indices];blocks=[self.source_blocks[i]for i in indices]
        self._bound_table=table;self._bound_blocks=blocks;self._root_proofs={};self._stop_proof=None
        needs_OOF=self.requires_OOF()
        self._block_folds=block_folds(blocks,seed)if needs_OOF else None
        self._block_OOF_available=not needs_OOF or self._block_folds is not None
        if needs_OOF and self._block_folds is not None and task!='regression':
            classes=set(y)
            # Repeated list membership was quadratic in TRAIN rows. The same
            # exact complements can be checked with one set per held fold.
            for held in self._block_folds:
                held_set=set(held)
                if {y[i]for i in range(len(y))if i not in held_set}!=classes:
                    self._block_OOF_available=False;break
        if needs_OOF and hasattr(self,'unit_contract'):
            geo=target.train_geometry(table)
            self.unit_contract=dict(role='TRAIN',unit_ids=ids,block_ids=blocks,roster_sha256=digest(ids),
                block_roster_sha256=digest(blocks),X_sha256=geo['X_sha256'],
                independent_exchangeable_original_units=False,conditional_within_block_exchangeability_assumed=True,basis=copy.deepcopy(self.basis))
        self.records.append(dict(stage='PRE_OOF_COLLECTION_BLOCK_BINDING',fold_policy=FOLD_POLICY,rows=len(ids),collection_codes=len(set(blocks)),
            block_roster_sha256=digest(blocks),folds=copy.deepcopy(self._block_folds),available=self._block_OOF_available,OOF_requested=needs_OOF,
            no_SEARCH_or_AUDIT_labels=True,not_whole_adaptive_prefix_OOF=True))
    def oof_partition(self,y,task,seed):
        if list(y)!=self.y or task!=self.task or seed!=self.seed:raise ValueError('OOF callback differs from actual TRAIN binding')
        if not self._block_OOF_available:raise ValueError('Unavailable collection-disjoint OOF must stop before callback')
        return copy.deepcopy(self._block_folds)
    def _filter(self,parent,values,parent_identity):
        if not values:return values
        if self.requires_OOF()and not self._block_OOF_available:
            self._stop_proof='INSUFFICIENT_COLLECTION_CLASS_SUPPORT_FOR_DISJOINT_OOF'
            self.records.append(dict(stage='UNAVAILABLE',parent=parent_identity,reason=self._stop_proof,decision='KEEP_PARENT_STRUCTURAL_STAGE'))
            return []
        if not support_scope(parent):return values
        from .scalable import digest
        with self._timed():
            if parent_identity not in self._root_proofs:
                table=self._bound_table;resources=getattr(self,'resources',None)
                if resources is not None:resources.reserve(len(table)*table.width*64+65536,'X-only exact native-root support proof');resources.check()
                encoded=parent.encoder.transform(table);m=parent.models[0];bins=m.backend.bin(m.binner,encoded)
                rows=[tuple(column[i]for column in bins)for i in range(len(table))]
                self._root_proofs[parent_identity]=root_support_certificate(parent,rows,parent_sha256=parent_identity,TRAIN_sha256=self.train_identity['source_sha256'])
            proof=self._root_proofs[parent_identity]
            if not proof['functional_equivalence']:return values
            keep=[]
            for item in values:
                covered=(item['gene']=='growth_policy'and item['value']in('leafwise','depthwise','lookahead')
                    or item['gene']=='split_program'and item['value']in(('OBJECTIVE_GAIN',),('OBJECTIVE_GAIN','BALANCE','MUL')))
                if covered:self.records.append(dict(stage='PRE_DIAGNOSIS_FUNCTIONAL_EXCLUSION',parent=parent_identity,choice=item['choice'],certificate=copy.deepcopy(proof),labels_used=False,SEARCH_used=False))
                else:keep.append(item)
            if not keep:self._stop_proof=PROOF
            return keep
    def exhaustion_reason(self,original):
        return self._stop_proof or super().exhaustion_reason(original)
    def _receipt_blocks(self,result):
        mechanism=result['mechanism_policy']
        if 'target_policy'in mechanism:mechanism['target_policy']['id']=TARGET_POLICY
        mechanism['block_policy']=dict(id=POLICY,fold_policy=FOLD_POLICY,target_policy=TARGET_POLICY,
            dependence='Collection codes may overlap SOURCE/SEARCH/AUDIT;only OOF folds exclude whole codes',
            interpretation='Held-out-subject development within one cohort;not a novel-occasion/source qualification',predictive_qualification=False)
        return result


class BlockFrontierIntrospection(_BlocksAndSupport,FrontierEvidenceIntrospection):
    """Actual P1 leaf evidence,blocked OOF and within-code null;still opt-in."""
    def __init__(self,*,source_units,source_blocks,basis,strategy='guided',ablate_P1=False,candidate_observer=None):
        super().__init__(unit_contract=None,strategy=strategy,ablate_P1=ablate_P1,candidate_observer=candidate_observer)
        self.source_units=tuple(source_units);self.source_blocks=tuple(source_blocks);self.basis=copy.deepcopy(basis)
    def begin(self,task,classes,table,y,seed):
        super().begin(task,classes,table,y,seed)
        with self._timed():self._bind(table,list(y),task,seed)
    def pending(self,parent,genes,parent_identity,seen,original):
        return self._filter(parent,super().pending(parent,genes,parent_identity,seen,original),parent_identity)
    def nominate(self,parent,pending,legacy_order,generation):
        result=super().nominate(parent,pending,legacy_order,generation)
        self.records[-1]['policy']=POLICY
        self.records[-1]['decision_trace']['exchangeability_null']='WITHIN_PREDECLARED_COLLECTION_CODE'
        return result
    def receipt(self):return self._receipt_blocks(super().receipt())


class BlockFixedOrderIntrospection(_BlocksAndSupport,FrontierFixedOrderIntrospection):
    def __init__(self,*,source_units,source_blocks,basis,candidate_observer=None):
        super().__init__(candidate_observer=candidate_observer)
        self.source_units=tuple(source_units);self.source_blocks=tuple(source_blocks);self.basis=copy.deepcopy(basis)
    def begin(self,task,classes,table,y,seed):
        super().begin(task,classes,table,y,seed)
        with self._timed():self._bind(table,list(y),task,seed)
    def pending(self,parent,genes,parent_identity,seen,original):
        return self._filter(parent,super().pending(parent,genes,parent_identity,seen,original),parent_identity)
    def receipt(self):return self._receipt_blocks(super().receipt())


@contextmanager
def blocked_diagnostic_scope(adapter_provider):
    """One explicitly attached research fit;ordinary globals restored on exit."""
    from . import scalable
    def folds(y,task,seed):return adapter_provider().oof_partition(y,task,seed)
    with patch.object(scalable,'oof_folds',folds),patch.object(target,'target_certificate',block_target_certificate):
        yield
