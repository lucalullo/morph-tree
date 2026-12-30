"""Freeze own verified primitives into an isolated source module,never a vendor learner."""
import ast,hashlib,json
from pathlib import Path
from .product_quality import AlgorithmExportResult
from .export_fidelity import EXACT_RUNTIME_QUALIFICATION
from dataclasses import asdict

def eligibility(estimator,*,_materialize_partition=False):
 """One qualified-trainer contract for reports,variants and public export.

 A representable source programme is not itself an isolated-refit certificate.
 The private generate() renderer retains its explicitly unqualified source path.
 """
 from .scalable import Family,digest
 from .refit_safety import recorded
 model=getattr(estimator,'model_',None);report=getattr(estimator,'report_',{});events=report.get('events',())
 registry_name='ordinary_training_qualification.json';registry_schema='P12_ORDINARY_SCOPED_PARITY_1'
 if type(model)is Family and model.genome.growth_program:
  from .growth_program import GrowthProgram
  program=GrowthProgram.parse(model.genome.growth_program)
  registry_name='atomic_training_qualification.json';registry_schema='P10_P12_EXACT_ATOMIC_PARITY_1'
  if program.kind.startswith('frontier'):
   registry_name='frontier_training_qualification.json';registry_schema='P12_NATIVE_FRONTIER_PARITY_1'
   if program.root_selection!='gain32':registry_name='partition_frontier_training_qualification.json';registry_schema='P12_NATIVE_PARTITION_FRONTIER_PARITY_1'
 frozen=bool(type(model)is Family and any(e['event']=='PROGRAM_FROZEN'and e['genome_sha256']==digest(model.genome.to_dict())for e in events))
 reason=None
 if model is None:reason='Not fitted'
 elif type(model)is not Family:reason='Unsupported executable family:research geometry needs a faithful exporter'
 elif recorded(report):reason='Experimental guarded full-fit policy has no qualified standalone export'
 elif not frozen:reason='Autonomous export requires a recorded freeze matching the active program'
 elif type(report.get('effective_seed',estimator.random_state))is not int:reason='Resolved recorded seed is required'
 elif not 0<=report.get('effective_seed',estimator.random_state)<2**32:reason='Autonomous trainer requires a recorded seed in [0,2**32);fitted predictor remains exportable'
 else:
  from .scalable_variants import active_metadata
  selection=next((e for e in reversed(events)if e['event']=='NUMERIC_SELECTION'),{})
  parameters=selection.get('retained_parameters')
  if active_metadata(estimator)['name']=='selected'and parameters is not None and parameters!=asdict(model.params):reason='Selected parameters differ from the recorded numerical decision'
 source_supported=reason is None;rendered=None;qualified=False;scope=None;key=None;qualification='SOURCE_UNSUPPORTED'
 if source_supported:
  spec=dict(task=estimator.task_,family=model.family,genome=model.genome.to_dict(),parameters=asdict(model.params),seed=report.get('effective_seed',estimator.random_state))
  key=hashlib.sha256(json.dumps(spec,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()
  from .persistence import read_regular_bytes
  registry=json.loads(read_regular_bytes(Path(__file__).resolve().parent/registry_name,65536))
  if(type(registry)is not dict or set(registry)!={'schema','entries'}or registry['schema']!=registry_schema
     or type(registry['entries'])is not dict or len(registry['entries'])>64):raise ValueError('Exact bounded standalone qualification registry required')
  # An unknown program needs no expensive source rendering. A known key is
  # only a candidate:generate() still verifies the full certificate,bundle
  # and current executable AST before reporting actual qualification.
  if key in registry['entries']:
   text,manifest=generate(spec,mutation_evidence=estimator.get_mutation_evidence()if _materialize_partition else(),allow_experimental=True)
   qualification=manifest['qualification'];qualified=manifest.get('autonomous_training_qualified') is True
   if qualified:
    scope=manifest['qualification_evidence']['qualification_scope']
    if _materialize_partition:rendered=text,manifest
  if not qualified:
   from .parametric_export import descriptors,registry as family_registry
   try:parameter_choices=descriptors(spec)
   except ValueError:parameter_choices=()
   parameter_family=parameter_choices[0]if parameter_choices else None
   registered=family_registry(Path(__file__).resolve().parent)['entries']if parameter_choices else{}
   registered_candidate=False
   for choice in parameter_choices:
    if choice['family_sha256']not in registered:continue
    registered_candidate=True
    text,manifest=generate(spec,parameter_family=True,allow_experimental=True,_parameter_description=choice)
    qualification=manifest['qualification'];qualified=manifest.get('autonomous_training_qualified')is True
    if qualified:
     parameter_family=choice;scope=manifest['qualification_evidence']['qualification_scope']
     if _materialize_partition:rendered=text,manifest
     break
   if not qualified and registered_candidate:reason='The registered parameter family does not bind this executable or environment'
   elif not qualified and key in registry['entries']:reason='Current standalone executable has no matching authentic parity certificate'
   elif not qualified:
    qualification='NO_EXACT_AUTHENTIC_REFERENCE'
    reason='No authentic exact-program or parameter-family parity certificate;predictor export remains separate'
 result=dict(supported=reason is None,source_supported=source_supported,training_qualified=qualified,
             frozen_before_numeric=frozen,reason=reason,qualification=qualification,qualification_scope=scope,program_sha256=key)
 if rendered is not None:result['_training_rendered']=rendered
 if source_supported and 'parameter_family'in locals() and parameter_family is not None:
  status=('EXACT_PROGRAM_QUALIFIED'if qualification==EXACT_RUNTIME_QUALIFICATION
          else'QUALIFIED'if qualified else'PARITY_PENDING')
  result['parameter_family']=dict(parameter_family,status=status)
 return result
def _atomic_parity(root,program_sha256,primitive_bundle_sha256):
 """Content-bound technical evidence, never a predictive-utility certificate."""
 from .persistence import read_regular_bytes
 value=json.loads(read_regular_bytes(root/'atomic_training_qualification.json',65536))
 if type(value)is not dict or set(value)!={'schema','entries'} or value['schema']!='P10_P12_EXACT_ATOMIC_PARITY_1' or type(value['entries'])is not dict or len(value['entries'])>64:
  raise ValueError('Bounded exact atomic qualification registry required')
 keys={'primitive_bundle_sha256','profile','training_rows','numeric_features','task','family','effective_splits','effective_path_qualified','isolated_retrain_parity','persistence_exact','reference_export_sha256','parity_receipt_sha256','actual_packet_receipt_sha256','qualification_scope'}
 for identity,item in value['entries'].items():
  hashes=[identity]+[item.get(k)for k in ('primitive_bundle_sha256','reference_export_sha256','parity_receipt_sha256','actual_packet_receipt_sha256')]if type(item)is dict else []
  if (type(item)is not dict or set(item)!=keys or len(hashes)!=5
      or any(type(h)is not str or len(h)!=64 or any(c not in '0123456789abcdef'for c in h)for h in hashes)
      or item['profile']not in ('atomic2','atomic3','compose','extend')
      or type(item['training_rows'])is not int or item['training_rows']!=384
      or type(item['numeric_features'])is not int or item['numeric_features']!=3
      or item['task']not in('regression','binary','multiclass') or item['family']not in('boost','bag')
      or type(item['effective_splits'])is not int or not 0<=item['effective_splits']<=3
      or type(item['effective_path_qualified'])is not bool
      or item['isolated_retrain_parity']is not True or item['persistence_exact']is not True
      or type(item['qualification_scope'])is not str or not item['qualification_scope']):
   raise ValueError('Exact scoped isolated-training evidence required')
  expected={'atomic2':2,'atomic3':3,'compose':2,'extend':3}[item['profile']]
  if (item['effective_path_qualified']and item['effective_splits']!=expected
      or not item['effective_path_qualified']and item['effective_splits']!=0):
   raise ValueError('Active-path qualification must match the actual trained topology')
 found=value['entries'].get(program_sha256)
 if found is not None:return None if found['primitive_bundle_sha256']!=primitive_bundle_sha256 else dict(found)
 return _frontier_parity(root,program_sha256,primitive_bundle_sha256)or _partition_parity(root,program_sha256,primitive_bundle_sha256)

def _frontier_parity(root,program_sha256,primitive_bundle_sha256):
 """Separate exact mixed-feature frontier evidence;preserve the old numeric contract."""
 from .persistence import read_regular_bytes
 try:raw=read_regular_bytes(root/'frontier_training_qualification.json',65536)
 except FileNotFoundError:return None
 value=json.loads(raw)
 if type(value)is not dict or set(value)!={'schema','entries'}or value['schema']!='P12_NATIVE_FRONTIER_PARITY_1'or type(value['entries'])is not dict or len(value['entries'])>64:raise ValueError('Bounded frontier parity evidence required')
 keys={'primitive_bundle_sha256','profile','training_rows','features','numeric_features','nominal_features','task','family','members','scalar_trees','effective_splits','active_joint_plans','proactive_joint_plans','effective_path_qualified','isolated_retrain_parity','persistence_exact','reference_export_sha256','parity_receipt_sha256','actual_packet_receipt_sha256','execution_receipt_sha256','qualification_scope'}
 for program,row in value['entries'].items():
  if type(row)is not dict or set(row)!=keys:raise ValueError('Exact frontier evidence fields required')
  hashes=[program]+[row[k]for k in('primitive_bundle_sha256','reference_export_sha256','parity_receipt_sha256','actual_packet_receipt_sha256','execution_receipt_sha256')]
  if any(type(h)is not str or len(h)!=64 or any(c not in'0123456789abcdef'for c in h)for h in hashes):raise ValueError('Exact frontier evidence hashes')
  numbers=('training_rows','features','numeric_features','nominal_features','members','scalar_trees','effective_splits','active_joint_plans','proactive_joint_plans')
  if(any(type(row[k])is not int for k in numbers)or row['profile']not in('frontier2','frontier3')
     or(row['training_rows'],row['features'],row['numeric_features'],row['nominal_features'])!=(384,5,4,1)
     or row['task']not in('regression','binary','multiclass')or row['family']not in('boost','bag')
     or row['members']!=(1 if row['family']=='boost'else 2)or row['scalar_trees']!=(6 if row['task']=='multiclass'else 2)
     or row['effective_splits']!=4 or not 0<row['proactive_joint_plans']<=row['active_joint_plans']<=64
     or any(row[k]is not True for k in('effective_path_qualified','isolated_retrain_parity','persistence_exact'))
     or type(row['qualification_scope'])is not str or not 0<len(row['qualification_scope'])<=4096):raise ValueError('Authentic tested frontier scope required')
 found=value['entries'].get(program_sha256)
 return None if found is None or found['primitive_bundle_sha256']!=primitive_bundle_sha256 else dict(found)

def _partition_parity(root,program_sha256,primitive_bundle_sha256):
 """Exact active 512x35 partition profiles;never broaden the old 384x5 registry."""
 from .persistence import read_regular_bytes
 try:raw=read_regular_bytes(root/'partition_frontier_training_qualification.json',65536)
 except FileNotFoundError:return None
 value=json.loads(raw)
 if(type(value)is not dict or set(value)!={'schema','entries'}or value['schema']!='P12_NATIVE_PARTITION_FRONTIER_PARITY_1'or type(value['entries'])is not dict or len(value['entries'])>64):raise ValueError('Bounded partition-frontier parity registry required')
 keys={'primitive_bundle_sha256','profile','root_selection','training_rows','features','numeric_features','nominal_features','task','family','members','scalar_trees','maximum_tree_splits','total_effective_splits','active_joint_plans','three_cut_plans','effective_path_qualified','isolated_retrain_parity','persistence_exact','reference_export_sha256','parity_receipt_sha256','actual_packet_receipt_sha256','execution_receipt_sha256','qualification_scope'}
 for program,row in value['entries'].items():
  if type(row)is not dict or set(row)!=keys:raise ValueError('Exact partition-frontier qualification fields required')
  hashes=[program]+[row[k]for k in('primitive_bundle_sha256','reference_export_sha256','parity_receipt_sha256','actual_packet_receipt_sha256','execution_receipt_sha256')]
  numbers=('training_rows','features','numeric_features','nominal_features','members','scalar_trees','maximum_tree_splits','total_effective_splits','active_joint_plans','three_cut_plans')
  if(any(type(h)is not str or len(h)!=64 or any(c not in'0123456789abcdef'for c in h)for h in hashes)
     or any(type(row[k])is not int for k in numbers)or row['profile']not in('frontier2','frontier3')or row['root_selection']!='partitions32'
     or(row['training_rows'],row['features'],row['numeric_features'],row['nominal_features'])!=(512,35,34,1)
     or row['task']not in('regression','binary','multiclass')or row['family']not in('boost','bag')
     or row['members']!=(1 if row['family']=='boost'else 2)or row['scalar_trees']!=(6 if row['task']=='multiclass'else 2)
     or row['maximum_tree_splits']!=4 or row['total_effective_splits']!=4*row['scalar_trees']or not 0<row['active_joint_plans']<=64
     or not 0<=row['three_cut_plans']<=row['active_joint_plans']
     or(row['three_cut_plans']!=0 if row['profile']=='frontier2'else row['three_cut_plans']==0)
     or any(row[k]is not True for k in('effective_path_qualified','isolated_retrain_parity','persistence_exact'))
     or type(row['qualification_scope'])is not str or not 0<len(row['qualification_scope'])<=4096):raise ValueError('Authentic tested partition-frontier scope required')
 found=value['entries'].get(program_sha256)
 return None if found is None or(primitive_bundle_sha256 is not None and found['primitive_bundle_sha256']!=primitive_bundle_sha256)else dict(found)

def _export_backend(root):
    """Keep the original trainer primitive bound to the reviewed runtime kernel."""
    runtime = (root / 'backend.py').read_bytes()
    if hashlib.sha256(runtime).hexdigest() != 'bb3edaa779f75e53915f9baf999b40858f7f22f1449df4d2ad3f83154236f0c3':
        raise ValueError('Unreviewed runtime split kernel')
    frozen = json.loads((root / 'qualified_export_backend.json').read_bytes())
    expected = '881d6025e72cd5675cd6da7b5b2e950d6ade97d63a25735321e5a739c27ef26c'
    if (type(frozen) is not dict or set(frozen) != {'schema', 'sha256', 'source'}
            or frozen['schema'] != 'MORPHTREE_EXPORT_BACKEND_1'
            or type(frozen['source']) is not str or frozen['sha256'] != expected
            or hashlib.sha256(frozen['source'].encode()).hexdigest() != expected):
        raise ValueError('Changed standalone split kernel')
    return frozen['source']


def sources(*,composed=False,frontier=False,root_selection='gain32',parameter_family=False):
 if root_selection not in('gain32','partitions32')or(root_selection!='gain32'and not(composed and frontier)):
  raise ValueError('Explicit partition-frontier primitive source required')
 root=Path(__file__).resolve().parent;out={};legacy={}
 if parameter_family:
  pass  # V2 selects the exact modern native compiler;descriptor gates its scope.
 elif not composed:
  frozen=json.loads((root/'legacy_export_primitives.json').read_bytes())
  if frozen.get('format')!='C40_QUALIFIED_PRIMITIVES_V1':raise ValueError('Qualified ordinary primitive bundle required')
  legacy=frozen['modules']
  if set(legacy)!={'config','tree','persistence'} or {k:hashlib.sha256(v.encode()).hexdigest() for k,v in legacy.items()}!=frozen['hashes']:raise ValueError('Changed ordinary export primitive bundle')
 elif not frontier:
  frozen=json.loads((root/'qualified_growth_primitives.json').read_bytes())
  if frozen.get('schema')!='P12_QUALIFIED_GROWTH_PRIMITIVE_1'or set(frozen['modules'])!={'growth_program'}or {k:hashlib.sha256(v.encode()).hexdigest()for k,v in frozen['modules'].items()}!=frozen['hashes']:raise ValueError('Changed qualified atomic export primitive')
  legacy=frozen['modules']
 elif root_selection=='gain32':
  frozen=json.loads((root/'qualified_frontier_primitives.json').read_bytes())
  if frozen.get('schema')!='P12_QUALIFIED_FRONTIER_PRIMITIVE_1'or set(frozen['modules'])!={'growth_program'}or {k:hashlib.sha256(v.encode()).hexdigest()for k,v in frozen['modules'].items()}!=frozen['hashes']:raise ValueError('Changed qualified frontier export primitive')
  legacy=frozen['modules']
 else:
  frozen=json.loads((root/'qualified_partition_frontier_primitives.json').read_bytes())
  if frozen.get('schema')!='P12_QUALIFIED_PARTITION_FRONTIER_PRIMITIVE_1'or set(frozen['modules'])!={'growth_program'}or {k:hashlib.sha256(v.encode()).hexdigest()for k,v in frozen['modules'].items()}!=frozen['hashes']:raise ValueError('Changed qualified partition-frontier primitive')
  legacy=frozen['modules']
 if 'persistence' not in legacy:
  # Standalone programs retain their qualified persistence implementation.
  # The installed model loader can evolve without changing their executable.
  frozen=json.loads((root/'qualified_export_persistence.json').read_bytes())
  if (type(frozen) is not dict or set(frozen)!={'schema','sha256','source'}
      or frozen['schema']!='P12_QUALIFIED_EXPORT_PERSISTENCE_1' or type(frozen['source']) is not str
      or hashlib.sha256(frozen['source'].encode('utf-8')).hexdigest()!=frozen['sha256']):
   raise ValueError('Changed qualified standalone persistence primitive')
  legacy=dict(legacy,persistence=frozen['source'])
 # Preserve the byte-identical predictor helpers in certified trainers.
 frozen=json.loads((root/'qualified_export_prediction_output.json').read_bytes())
 if (type(frozen) is not dict or set(frozen)!={'schema','sha256','source'}
     or frozen['schema']!='P12_QUALIFIED_EXPORT_PREDICTION_OUTPUT_1' or type(frozen['source']) is not str
     or hashlib.sha256(frozen['source'].encode('utf-8')).hexdigest()!=frozen['sha256']):
  raise ValueError('Changed qualified standalone prediction primitive')
 legacy=dict(legacy,prediction_output=frozen['source'],backend=_export_backend(root))
 pending=['booster','scalable_backend','scalable_data','scalable_target','prediction_output','persistence','_experimental.sampling']
 if parameter_family:pending.append('family_training')
 while pending:
  name=pending.pop()
  if name in out:continue
  file=root/(name.replace('.','/')+'.py')
  if not file.is_file():raise ValueError('Unsupported primitive dependency:'+name)
  text=legacy[name] if name in legacy else file.read_text('utf8');tree=ast.parse(text);out[name]=text
  for node in ast.walk(tree):
   if isinstance(node,ast.ImportFrom)and node.level:
    base=name.split('.')[:-node.level];target='.'.join(base+([node.module]if node.module else[]))
    if not node.module:raise ValueError('Unresolved primitive module import')
    pending.append(target)
   if isinstance(node,ast.Import):
    if any(a.name.split('.')[0]in('morphtree','optuna','sklearn','xgboost','lightgbm','catboost')for a in node.names):raise ValueError('Runtime/vendor dependency in autonomous primitive')
   if isinstance(node,ast.ImportFrom)and not node.level and node.module and node.module.split('.')[0]in('morphtree','optuna','sklearn','xgboost','lightgbm','catboost'):raise ValueError('External learner/runtime dependency')
 out['_experimental']='';return dict(sorted(out.items()))
# Keep the standalone score bound to the reviewed executable AST.
# Public estimator refactors must not alter a certified artifact.
_AUTONOMOUS_SCORE = """ def score(self,X,y):
     if controlled_source(y):raise ValueError('Controlled sources cannot use ordinary scoring')
     if isinstance(y,(str,bytes,dict)) or getattr(y,'ndim',1)!=1 or not hasattr(y,'__len__'):
         raise ValueError('score requires nonempty aligned scalar targets')
     prediction=self.predict(X);n=len(prediction)
     if not n or len(y)!=n:raise ValueError('score requires nonempty aligned scalar targets')
     res=Resources(self.memory_budget,self.time_budget)
     regression=not self.classifier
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
     return result"""


def generate(spec,*,mutation_evidence=(),allow_experimental=False,parameter_family=False,_parameter_description=None):
 if type(allow_experimental)is not bool:raise ValueError('Explicit experimental source opt-in required')
 if type(parameter_family)is not bool:raise ValueError('Explicit parametric source selection required')
 if not parameter_family and _parameter_description is not None:raise ValueError('Explicit parameter-family rendering is required')
 if type(spec) is not dict or set(spec)!={'task','family','genome','parameters','seed'}:
  raise ValueError('Unsupported executable program: exact native C40 fields required; research geometry needs its own qualified exporter')
 if type(spec['seed']) is not int or not 0<=spec['seed']<2**32:raise ValueError('Autonomous trainer requires a resolved integer seed in [0,2**32)')
 from . import __version__
 from .config import AlgorithmGenome,HyperParams,validate_task_genome
 root=Path(__file__).resolve().parent
 # Only inert finite JSON values enter generated literals;never repr arbitrary
 # caller/report objects. Class labels and fitted data are not embedded.
 raw=json.dumps(dict(spec=spec,evidence=mutation_evidence),allow_nan=False,sort_keys=True)
 if len(raw.encode('utf8'))>1024**2:raise MemoryError('Bounded frozen program metadata')
 clean=json.loads(raw);spec=clean['spec'];mutation_evidence=clean['evidence']
 if spec['family']not in('boost','bag')or spec['task']not in('binary','multiclass','regression'):raise ValueError('Unsupported autonomous program')
 validate_task_genome(spec['task'],AlgorithmGenome(**spec['genome']));HyperParams(**spec['parameters'])
 composed=bool(spec['genome'].get('growth_program'))
 description=None
 if parameter_family:
  from .parametric_export import selected_descriptor
  description=selected_descriptor(spec,_parameter_description)
 if composed:
  from .growth_program import GrowthProgram
  program=GrowthProgram.parse(spec['genome']['growth_program'])
  frontier=program.kind.startswith('frontier')
 else:frontier=False
 primitives=sources(composed=composed,frontier=frontier,root_selection=program.root_selection if composed else'gain32',parameter_family=parameter_family);hashes={k:hashlib.sha256(v.encode()).hexdigest()for k,v in primitives.items()};bundle=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
 original=(root/'scalable.py').read_text('utf8');node=next(n for n in ast.parse(original).body if isinstance(n,ast.ClassDef)and n.name=='Family');family=ast.get_source_segment(original,node)
 manifest=dict(format='MORPHTREE_FROZEN_AUTONOMOUS_C40',task=spec['task'],family=spec['family'],primitive_bundle_sha256=bundle,dependencies=['numpy>=1.26,<3'],backend='Python histogram and traversal primitives',search_repeated=False,qualification='CURRENT_EXPORT_REQUIRES_SCOPE_SPECIFIC_PARITY',historical_qualification_reference='C40_V6_LIVE_PARITY_IN_TESTED_SCOPE',mutation_evidence=list(mutation_evidence),fitted_weights_included=False)
 manifest.update(morphtree_version=__version__,format_version=1,
  program_sha256=hashlib.sha256(json.dumps(spec,sort_keys=True,separators=(',',':')).encode('utf8')).hexdigest(),
  feature_semantics='Fit preprocessing on the new training input. Preserve fitted feature order, nominal equality and explicit missing/unseen codes.',
  limitations=['Frozen learning program only','Python backend','Parity evidence covers the C40 v6 frozen-program matrix on Windows x64 / Python 3.12.10'])
 if composed:
  from .growth_program import GrowthProgram
  program=GrowthProgram.parse(spec['genome']['growth_program'])
  manifest.update(format='MORPHTREE_FROZEN_ATOMIC_GROWTH_V1',format_version=2,qualification='SOURCE_VERIFIED_LIVE_PARITY_PENDING',growth_instructions=list(program.instructions()),historical_qualification_reference=None,autonomous_training_qualified=False)
  manifest['limitations']=['Frozen atomic learning program; not repetition of evolutionary nomination','P3/P5 numeric profile restrictions are enforced at fit','No authentic parity certificate for this exact program and primitive bundle','Python backend only; native execution remains separately blocked']
  if frontier:
   manifest.update(format='MORPHTREE_FROZEN_ATOMIC_FRONTIER_V1',qualification='EXPERIMENTAL_SOURCE_VERIFIED_TRAINING_PARITY_PENDING')
   manifest['limitations'][1]='Experimental leaf-frontier planner;explicit numeric/nominal scope and top32 roots per leaf;not globally optimal'
   if program.root_selection!='gain32':
    manifest.update(format='MORPHTREE_FROZEN_PARTITION_FRONTIER_V1',experimental_root_selection=program.root_selection)
    manifest['limitations'][1]='Experimental partition frontier:32unique ordered partitions from at most64ranked roots;owning memory reservation;not globally optimal'
  evidence=None if parameter_family else _atomic_parity(root,manifest['program_sha256'],bundle)
  if evidence is not None:
   if evidence['task']!=spec['task']or evidence['family']!=spec['family']:raise ValueError('Parity certificate task/family differs from the frozen program')
   manifest.update(isolated_training_parity_verified=True,effective_growth_observed=evidence['effective_path_qualified'],qualification_evidence=evidence)
   if evidence['effective_path_qualified']:
    manifest.update(qualification='AUTHENTIC_ISOLATED_PARITY_IN_TESTED_FRONTIER_SCOPE'if frontier else'AUTHENTIC_ISOLATED_PARITY_IN_TESTED_NUMERIC_SCOPE',autonomous_training_qualified=True)
    manifest['limitations'][2]=evidence['qualification_scope']
   else:
    manifest.update(qualification='AUTHENTIC_PARITY_INACTIVE_GROWTH_PATH_ONLY',autonomous_training_qualified=False)
    manifest['limitations'][2]='Source/isolated refit matched a one-leaf result; a nonconstant composed path remains unqualified'
 template=(root/'frozen_template.py.txt').read_text('utf8');license_text=(root/'LICENSE_EXPORT.txt').read_text('utf8')
 if parameter_family:
  before="""  for i in range(1 if SPEC['family']=='boost'else hp.n_estimators):
   res.check();actual=hp if SPEC['family']=='boost'else replace(hp,n_estimators=1,learning_rate=1.)
   if SPEC['family']=='bag':
    ids=bootstrap(labels,task,self.random_state+i+1);xx=enc.transform(table.take(ids));yy=array(labels.typecode,(labels[k]for k in ids))
   else:xx,yy=encoded,labels"""
  after="  for i,actual,xx,yy in _component('family_training').member_inputs(SPEC['family'],task,hp,self.random_state,table,labels,enc,encoded,res.check):"
  if template.count(before)!=1:raise ValueError('The parameter-family member recipe must match the native training loop')
  template=template.replace(before,after)
  manifest.update(format='MORPHTREE_ORDINARY_PARAMETER_FAMILY_V1',parameter_family=description,
                  qualification='PARAMETRIC_SOURCE_VERIFIED_PARITY_PENDING',autonomous_training_qualified=False)
  if description['schema']=='P12_ORDINARY_PARAMETER_FAMILIES_2':
   manifest['format']='MORPHTREE_FROZEN_PARAMETER_FAMILY_V2'if composed else'MORPHTREE_ORDINARY_PARAMETER_FAMILY_V2'
   if composed:
    manifest['limitations']=['Frozen learner only;no adaptive nomination,SEARCH or guard policy',
        'Exact Python backend and declared canonical growth/input contract',
        'No authentic family parity until its complete source-bound V2 study is registered']
   from .parametric_export import TYPED_V2_BRANCHES
   numeric_minimum=('ordinary_bins8_minimum','ordinary_bins8_four_leaves','frontier_bins8_minimum','typed_capacity')
   contract=description.get('contract_kind')
   if contract in TYPED_V2_BRANCHES or contract in numeric_minimum:
    before="  if len(labels)!=len(table)or task!=SPEC['task']:raise ValueError('Aligned labels and frozen task required')"
    after=before+"""
  if table.width!=3 or any(kind!='numeric'for kind in table.kinds):raise ValueError('Typed family requires three observed numeric features')
  for j in range(3):
   for index,value in enumerate(table.column(j)):
    if index%256==0:res.check()
    if not math.isfinite(value):raise ValueError('Typed family does not admit missing or nonfinite training features')"""
    if template.count(before)!=1:raise ValueError('Exact typed profile guard insertion required')
    template=template.replace(before,after)
 if frontier or(parameter_family and composed):
  old_call='   model.fit(xx,yy,callback=lambda *_:res.check()or True)'
  new_call="   with _component('growth_program').operation_scope(res.check):\n    model.fit(xx,yy,callback=lambda *_:res.check()or True)"
  if template.count(old_call)!=1:raise ValueError('Exact frontier-only operation-scope rendering required')
  template=template.replace(old_call,new_call)
 text=template
 values={'__FROZEN_SPEC__':repr(spec),'__FROZEN_SOURCES__':repr(primitives),'__FROZEN_HASHES__':repr(hashes),'__FROZEN_MANIFEST__':repr(manifest),'__FROZEN_LICENSE__':repr(license_text),'__FROZEN_FAMILY_CLASS__':family,'__FROZEN_SCORE_METHOD__':_AUTONOMOUS_SCORE}
 for key,value in values.items():
  if text.count(key)!=1:raise ValueError('Exact verified template placeholders')
  text=text.replace(key,value)
 from .export_fidelity import executable_identity,authentic_fidelity
 identity=executable_identity(text)
 manifest['executable_ast_sha256']=identity['executable_ast_sha256']
 if composed and not parameter_family:
  fidelity=authentic_fidelity(root,identity,evidence)
  manifest['current_executable_fidelity']=fidelity
  if manifest.get('autonomous_training_qualified')is True and not fidelity['matches']:
   manifest.update(qualification='SOURCE_VERIFIED_EXECUTION_PARITY_PENDING',autonomous_training_qualified=False,
                   historical_isolated_training_parity_preserved=True,isolated_training_parity_verified=False)
   manifest['limitations'].append('Current executable template differs from the authentic refit reference;no current autonomous-parity claim')
 elif not parameter_family:
  from .export_fidelity import ordinary_parity
  evidence=ordinary_parity(root,identity,task=spec['task'],family=spec['family'])
  fidelity=authentic_fidelity(root,identity,evidence)
  manifest.update(current_executable_fidelity=fidelity,autonomous_training_qualified=False)
  if evidence is not None and fidelity['matches']:
   manifest.update(qualification='AUTHENTIC_ISOLATED_PARITY_IN_TESTED_ORDINARY_SCOPE',
                   isolated_training_parity_verified=True,autonomous_training_qualified=True,qualification_evidence=evidence)
   manifest['limitations'][2]=evidence['qualification_scope']
 else:
  from .parametric_export import evidence as parameter_evidence
  evidence=parameter_evidence(root,description,identity)
  manifest['current_executable_fidelity']=dict(matches=evidence is not None,
      status='PARAMETRIC_CODE_CONTRACT_MATCH'if evidence is not None else'PARAMETRIC_PARITY_PENDING')
  if evidence is not None:
   manifest.update(qualification='AUTHENTIC_PARITY_IN_DECLARED_PARAMETER_FAMILY',
       autonomous_training_qualified=True,isolated_training_parity_verified=True,qualification_evidence=evidence)
   manifest['limitations'][2]=evidence['qualification_scope']
  else:
   from .export_fidelity import exact_runtime_parity
   exact=exact_runtime_parity(root,description,identity,text)
   if exact is not None:
    manifest.update(qualification=EXACT_RUNTIME_QUALIFICATION,autonomous_training_qualified=True,
        isolated_training_parity_verified=True,qualification_evidence=exact,
        current_executable_fidelity=dict(matches=True,status='EXACT_RUNTIME_CODE_CONTRACT_MATCH'))
    manifest['limitations'][2]=exact['qualification_scope']
   elif not allow_experimental:
    raise ValueError('Unqualified parameter-family source requires explicit experimental opt-in')
 # Only inert provenance changes in this second rendering. The actual learning,
 # preprocessing,persistence and prediction code has already been hashed.
 values['__FROZEN_MANIFEST__']=repr(manifest);text=template
 for key,value in values.items():text=text.replace(key,value)
 if executable_identity(text)!=identity:raise ValueError('Manifest rendering changed executable training code')
 if len(text.encode('utf8'))>8*1024**2:raise MemoryError('Bounded autonomous source')
 compile(text,'<frozen-program>','exec')
 if composed and program.root_selection!='gain32'and not allow_experimental and manifest.get('autonomous_training_qualified')is not True:
  raise ValueError('Partition-frontier requires exact genuine standalone qualification;explicit experimental source is unqualified')
 return text,manifest
def export(estimator,path,*,return_format='result'):
 from .artifact_paths import local_artifact_path
 path=local_artifact_path(path)
 from .scalable import verify_source_identity
 from .persistence import atomic_text,read_regular_bytes
 from dataclasses import asdict
 verify_source_identity()
 if not hasattr(estimator,'model_'):raise RuntimeError('Not fitted')
 admission=eligibility(estimator,_materialize_partition=True)
 if not admission['supported']:raise ValueError(admission['reason'])
 if return_format not in('result','sha256'):raise ValueError('result or sha256')
 spec=dict(task=estimator.task_,family=estimator.model_.family,genome=estimator.model_.genome.to_dict(),parameters=asdict(estimator.model_.params),seed=estimator.report_.get('effective_seed',estimator.random_state))
 text,manifest=admission['_training_rendered']
 qualified=manifest.get('autonomous_training_qualified')is True
 if not qualified:raise ValueError('Qualified standalone admission and generated manifest disagree')
 # Source compilation is checked before writing;isolated import and LIVE
 # equivalence have separate qualification receipts,never inferred here.
 res=estimator._serialization_resources('Autonomous training source');res.reserve(len(text.encode('utf8'))*4,'Autonomous source workspace');atomic_text(Path(path),text);raw=read_regular_bytes(path,8*1024**2)
 if raw!=text.encode('utf8'):raise IOError('Autonomous source readback differs')
 checksum=hashlib.sha256(raw).hexdigest()
 if return_format=='sha256':return checksum
 return AlgorithmExportResult('SOURCE_VERIFIED',str(Path(path).absolute()),spec['family'],'python',tuple(manifest['dependencies']),qualified,checksum,tuple(manifest['limitations']))
