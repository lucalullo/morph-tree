"""Readable views preserve every original receipt;no training or policy changes."""
import copy,hashlib,html,json,math
from array import array
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
def program_diff(before,after):
 from .config import AlgorithmGenome
 a=AlgorithmGenome(**before).to_dict();b=AlgorithmGenome(**after).to_dict()
 return {k:dict(before=a.get(k,[]),after=b.get(k,[]))for k in dict.fromkeys((*a,*b)) if a.get(k,[])!=b.get(k,[])}

def classify_change(parent_program, child_program, parent_parameters, child_parameters):
 if set(parent_parameters)!=set(child_parameters):raise ValueError('Comparable numerical parameter schemas required')
 changes=program_diff(parent_program,child_program)
 numeric={key:dict(before=parent_parameters[key],after=child_parameters[key])
          for key in parent_parameters if parent_parameters[key]!=child_parameters[key]}
 kind='STRUCTURAL_AND_NUMERIC' if changes and numeric else 'STRUCTURAL' if changes else 'NUMERIC_ONLY' if numeric else 'NO_OP'
 return kind,changes,numeric

def executable_changes(changes, parameters):
 """Return rules that can execute, and rules proved inactive by this budget."""
 active=dict(changes);inactive={}
 growth=changes.get('growth_policy')
 if (growth and {growth['before'],growth['after']}=={'leafwise','depthwise'}
         and (parameters['max_depth']==1 or parameters['max_leaves']<=2)):
  active.pop('growth_policy')
  inactive['growth_policy']='AT_MOST_ONE_SPLIT_NO_COMPETING_FRONTIER'
 elif growth and parameters['max_depth']==1:
  active.pop('growth_policy')
  inactive['growth_policy']='ROOT_ONLY_NO_LOOKAHEAD_OR_COMPETING_FRONTIER'
 return active,inactive

def prediction_identity(values,task,check):
 """Hash all ordered SEARCH outputs without serializing rows into the report."""
 digest=hashlib.sha256(task.encode('ascii'))
 for start in range(0,len(values),4096):
  check();rows=values[start:start+4096]
  scalars=(v for row in rows for v in row) if task=='multiclass' else iter(rows)
  digest.update(array('d',(0. if value==0. else value for value in scalars)))
 return digest.hexdigest()

def structural_decision(parent_loss,child_loss,parent_prediction,child_prediction):
 if not math.isfinite(parent_loss) or not math.isfinite(child_loss):
  raise ValueError('Finite paired SEARCH losses required')
 margin=1e-4*max(1.,abs(parent_loss))
 if parent_prediction==child_prediction:
  if parent_loss!=child_loss:raise ValueError('Identical SEARCH outputs returned different paired losses')
  return 'ROLLBACK','IDENTICAL_PREDICTIONS_ON_PAIRED_SEARCH',margin
 if child_loss<parent_loss-margin:return 'ACCEPT','SEARCH_IMPROVEMENT_EXCEEDS_MARGIN',margin
 return 'ROLLBACK','SEARCH_LOSS_INCREASED' if child_loss>parent_loss else 'SEARCH_IMPROVEMENT_WITHIN_MARGIN',margin
def table(title,values):return '<section><strong>'+html.escape(title)+'</strong><table>'+''.join('<tr><th>'+html.escape(str(k))+'</th><td>'+html.escape(str(v))+'</td></tr>'for k,v in values.items())+'</table></section>'

def relative_loss_reduction(parent_loss,child_loss):
 if not parent_loss:return None
 value=(parent_loss-child_loss)/abs(parent_loss)
 return value if math.isfinite(value) else None

def mutation_lineage(events):
 """Read ancestry without copying predictions, comparisons or audit payloads."""
 depth={}
 for event in events:
  if event['event']!='MUTATION':continue
  parent=event['parent_sha256'];parent_depth=depth.setdefault(parent,0)
  if event['decision']=='ACCEPT':depth[event['child_sha256']]=parent_depth+1
  retained=event['child_sha256']if event['decision']=='ACCEPT'else parent
  yield event,parent_depth,retained,depth[retained]
@dataclass(frozen=True)
class ExportResult:
 status:str
 path:str
 algorithm:str
 format:str
 dependencies:tuple
 autonomous:bool
 sha256:str
 limitations:tuple=()
 def __repr__(self):
  return (f'ExportResult(status={self.status!r}, path={self.path!r}, '
          f'algorithm={self.algorithm!r}, format={self.format!r}, dependencies={self.dependencies!r}, '
          f'autonomous={self.autonomous!r}, limitations={self.limitations!r})')
 def _repr_html_(self):return table('MorphTree export',self.__dict__)
class AlgorithmExportResult(str,ExportResult):
 """Structured in notebooks and still usable as the historical SHA-256 string."""
 def __new__(cls,status,path,algorithm,format,dependencies,autonomous,sha256,limitations=()):
  return str.__new__(cls,sha256)
 __repr__=ExportResult.__repr__
 __hash__=str.__hash__
 def __getnewargs__(self):
  return (self.status,self.path,self.algorithm,self.format,self.dependencies,self.autonomous,self.sha256,self.limitations)
class SearchReport(dict):
 """dict-compatible view:keys,values,equality and JSON serialization unchanged."""
 def __init__(self,values,*,overview=None):
  super().__init__(values);self._overview=overview or {}
 def __repr__(self):return f'MorphTree SearchReport(status={self.get("status","not recorded")!r}, events={len(self.get("events",[]))}; dictionary access preserves all technical fields)'
 def _repr_html_(self):return table('MorphTree search report',dict(status=self.get('status','not recorded'),events=len(self.get('events',[])),**self._overview,technical_data='Use dict(report) or JSON to inspect every original field'))
class AlgorithmView(dict):
 def _values(self):
  p=self['program'];return dict(family=p['family'],task=p['task'],**p['genome'],parameters=self['parameters'],scope=self['scope'])
 def __repr__(self):return 'MorphTree frozen learning program\n'+'\n'.join(str(k)+': '+str(v)for k,v in self._values().items())
 def _repr_html_(self):return table('MorphTree frozen learning program',self._values())
class NumericReport(SearchReport):
 def _values(self):
  best=self['best_trial'];reason=self['decision_reason']
  if reason=='OPTUNA_COMPLETED_NO_IMPROVEMENT_PREVIOUS_CONFIGURATION_RETAINED':reason='Optuna completed - no improvement - previous configuration retained'
  return dict(outcome=reason,fit_status=self['fit_status'],trials_planned=self['trials_planned'],trials_completed=len(self['trials']),trials_asked=self['trials_asked'],trials_not_started=self['trials_not_started'],trial_numbers_without_result=self['trial_numbers_without_result'],best_Optuna_trial=None if best is None else best['number'],best_Optuna_SEARCH=None if best is None else best['SEARCH'],best_Optuna_parameters=None if best is None else best['parameters'],baseline_SEARCH=self['baseline_SEARCH'],retained_SEARCH=self['retained_SEARCH'],retained_parameters=self['retained_parameters'],active_model_parameters=self['active_model_parameters'],metric_scope=self['metric_scope'])
 def __repr__(self):return 'MorphTree final numeric selection\n'+'\n'.join(str(k)+': '+str(v)for k,v in self._values().items())
 def _repr_html_(self):
  return table('MorphTree final numeric selection',self._values())+''.join(
      table('Trial '+str(e['number']),dict(outcome=e['outcome'],SEARCH=e.get('SEARCH'),parameters=e.get('parameters')))
      for e in self['trial_outcomes'])
class MutationHistory(list):
 def _repr_html_(self):
  sections = ['<p>Mutation comparisons use internal SEARCH. Independent generalization requires separate evidence.</p>']
  for row in self:
   receipt = row.get('structural_evidence') or row
   comparison = receipt.get('comparison') or {}
   state = 'Historical attribution unavailable'
   if receipt.get('event') == 'MUTATION_AUDIT':
    state = {
     'NO_OP': 'Equivalent before training',
     'ACCEPT': 'Structural acceptance on SEARCH',
     'ROLLBACK': 'Rolled back after SEARCH',
     'REJECTED': 'Rejected comparison',
    }.get(row.get('decision'), 'Unverified decision')
    if receipt.get('reason') == 'IDENTICAL_PREDICTIONS_ON_PAIRED_SEARCH':
     state = 'Identical predictions on SEARCH'
   sections.append(table('Mutation '+str(row['generation']),dict(
      attempt_index=row['generation'],parent_lineage_depth=row.get('parent_genealogical_depth'),
      retained_lineage_depth=row.get('retained_genealogical_depth'),
      parent_sha256=row.get('parent_sha256'),child_sha256=row.get('child_sha256'),retained_sha256=row.get('retained_sha256'),
      temporary_parent_branch=row.get('temporary_parent_branch'),temporary_parent_family=row.get('temporary_parent_family'),
      belongs_to_final_branch=row.get('belongs_to_final_branch'),
      operator=row.get('operator'), state=state, classification=row.get('classification'),
      changed_genes=row.get('changed_genes'), executable_changes=row.get('executable_changes'),
      inactive_changes=row.get('inactive_changes'), numeric_changes=row.get('numeric_changes'),
      SEARCH_metric=comparison.get('metric'), parent_SEARCH=row.get('parent_SEARCH'),
      child_SEARCH=row.get('child_SEARCH'), margin=comparison.get('minimum_improvement'),
      decision=row.get('decision'), reason=row.get('reason'))))
  return ''.join(sections)
class EvaluationReport(dict):
 def __repr__(self):return f'External evaluation (independence unverified): {self["metrics"]!r}'
 def _repr_html_(self):return table('External evaluation (independence unverified)',self['metrics'])


def _binary_auc(positive, scores, check):
 """Mann–Whitney AUC with half credit for tied scores."""
 import numpy as np

 n = len(positive)
 positives = int(np.count_nonzero(positive))
 if positives == 0 or positives == n:
  return None
 check()
 order = np.argsort(scores, kind='stable')
 ordered_scores = scores[order]
 starts = np.r_[0, np.flatnonzero(ordered_scores[1:] != ordered_scores[:-1]) + 1]
 ends = np.r_[starts[1:], n]
 cumulative = np.r_[0, np.cumsum(positive[order], dtype=np.int64)]
 group_positive = cumulative[ends] - cumulative[starts]
 earlier_negative = starts - cumulative[starts]
 group_negative = ends - starts - group_positive
 wins = np.sum(group_positive * (earlier_negative + .5 * group_negative))
 check()
 return float(wins / (positives * (n - positives)))


def _classification_metrics(self, X, y):
 import numpy as np
 from .scalable_target import label_scalar

 prob = self.predict_proba(X)
 n = len(prob)
 if not n or len(y) != n:
  raise ValueError('Nonempty aligned external targets')
 classes = list(self.classes_)
 resources = self._resources()
 resources.reserve(n * (len(classes) * 16 + 192) + len(classes)**2 * 56,
                   'Classification evaluation, ranking,confusion and descriptive reliability workspace')
 index = {value: i for i, value in enumerate(classes)}
 try:
  target = np.fromiter((index[label_scalar(value)] for value in islice(iter(y), n + 1)), dtype=np.intp)
 except (KeyError, TypeError):
  raise ValueError('External labels must belong to fitted classes') from None
 if target.shape != (n,):
  raise ValueError('Nonempty aligned external targets')

 binary = self.task_ == 'binary'
 chosen = (prob[:, 1] >= .5).astype(np.intp) if binary else prob.argmax(axis=1)
 confusion = np.zeros((len(classes), len(classes)), dtype=np.intp)
 np.add.at(confusion, (target, chosen), 1)
 support = confusion.sum(axis=1)
 true_positive = confusion.diagonal()
 recall = np.divide(true_positive, support, out=np.full(len(classes), np.nan), where=support > 0)
 f1_denominator = support + confusion.sum(axis=0)
 f1 = np.divide(2. * true_positive, f1_denominator, out=np.zeros(len(classes)), where=f1_denominator > 0)
 auc = None
 if np.all(support):
  columns = (1,) if binary else range(len(classes))
  auc = float(np.mean([_binary_auc(target == i, prob[:, i], resources.check) for i in columns]))
 # Descriptive fixed-bin reliability only. No recalibration or SEARCH changes.
 # Brier uses the full class-vector squared norm for both binary/multiclass.
 # Same class-vector Brier arithmetic,without a k-by-k identity matrix,
 # a full one-hot target matrix and an additional full squared difference.
 # Preserve each row's reduction and the final ordered mean exactly.
 brier = np.empty(n, dtype=float)
 for start in range(0, n, 4096):
  resources.check()
  stop = min(start + 4096, n)
  difference = prob[start:stop].copy()
  difference[np.arange(stop-start), target[start:stop]] -= 1.
  np.square(difference, out=difference)
  brier[start:stop] = difference.sum(axis=1)
  del difference
 confidence = prob[np.arange(n), chosen]
 correct = (target == chosen).astype(float)
 bin_ids = np.minimum((confidence * 10).astype(np.intp), 9)
 reliability = []
 for bin_id in range(10):
  mask = bin_ids == bin_id
  count = int(np.count_nonzero(mask))
  reliability.append(dict(lower=bin_id / 10., upper=(bin_id + 1) / 10.,
       count=count, confidence=float(np.mean(confidence[mask])) if count else None,
       accuracy=float(np.mean(correct[mask])) if count else None))
 ece = sum(row['count'] / n * abs(row['confidence'] - row['accuracy']) for row in reliability if row['count'])
 return dict(accuracy=float(np.mean(target == chosen)),
             balanced_accuracy=float(np.mean(recall)) if np.isfinite(recall).all() else None,
             recall=[float(value) if np.isfinite(value) else None for value in recall],
             classes=classes, confusion=confusion.tolist(),
             log_loss=float(np.mean(-np.log(np.clip(prob[np.arange(n), target], 1e-15, 1.)))),
             class_support=support.tolist(), brier_class_vector=float(np.mean(brier)),
             confidence_ece_10=float(ece), reliability_10=reliability,
             calibration_scope='Descriptive fixed confidence bins;not evidence of calibrated probabilities or a future-risk guarantee',
             f1_macro=float(np.mean(f1)), roc_auc=auc,
             roc_auc_scope='BINARY_POSITIVE_CLASSES_1' if binary else 'MULTICLASS_MACRO_OVR')
def _score_prediction(self,prediction,y):
        # Exact existing score arithmetic/validation, using an already computed prediction.
        from .source_markers import controlled_source
        from .scalable_data import scalar
        from .scalable_target import label_scalar
        from .resource_plan import inference_seconds
        self._ordinary_context_guard()
        if controlled_source(y):raise ValueError('Controlled sources cannot use ordinary scoring')
        if isinstance(y,(str,bytes,dict)) or getattr(y,'ndim',1)!=1 or not hasattr(y,'__len__'):
            raise ValueError('score requires nonempty aligned scalar targets')
        n=len(prediction)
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

class ProductView:
 def _selection_context(self):
  """Bind displayed loss to actual phase weights, without new inference."""
  report=getattr(self,'report_',{});events=report.get('events',())
  final=next((e for e in reversed(events)if e['event']=='FINAL_MODEL'),{})
  baseline=next((e for e in reversed(events)if e['event']=='NUMERIC_BASELINE'),{})
  selection=next((e for e in reversed(events)if e['event']=='NUMERIC_SELECTION'),{})
  checkpoint=report.get('status')=='PRESERVED_VERIFIED_TRAIN_ANCHOR_NOT_FINAL_REFIT'and not final
  active=None;role=None;loss=None
  if hasattr(self,'model_'):
   from .scalable_variants import resolve
   active,item=resolve(self,'selected');role=item['source_role']
   if active=='pure':loss=baseline.get('SEARCH')
   elif role=='TRAIN':
    loss=selection.get('retained_SEARCH',final.get('SEARCH_primary_before_refit'))
    if loss is None and checkpoint:loss=report.get('last_verified_anchor',{}).get('SEARCH')
  guard=next((e for e in reversed(events)if e['event']=='REFIT_COMPARISON'),None)
  return dict(active_variant=active,active_training_role=role,active_model_SEARCH_loss=loss,
   SEARCH_loss_applies_to_active_model=loss is not None and(checkpoint or loss==final.get('SEARCH_primary_before_refit')),
   selection_loss_scope='Recorded SEARCH on the preserved TRAIN checkpoint;training procedure incomplete'if checkpoint else'Internal SEARCH before full refit;not a measurement of TRAIN_FULL weights',
   SEARCH_error_control='Historical deterministic margin;no post-selection or family-wise statistical guarantee',
   refit_comparison_scope='SOURCE in-sample comparison,not future validation'if guard else None,
   refit_decision=guard.get('decision')if guard else None)
 def get_family_contract(self):
  """Native-family applicability and explicit qualification limits;zero fit."""
  from .family_contracts import estimator_contract
  return estimator_contract(self)
 def get_capabilities(self,*,include_experimental=True):
  """Evidence and applicability of the installed grammar, without training."""
  from .capabilities import capabilities
  return capabilities(include_experimental=include_experimental)
 def summary(self):
  fitted=hasattr(self,'model_');report=getattr(self,'report_',{});events=report.get('events',[])
  mutations=[e for e in events if e['event']=='MUTATION_AUDIT'] or [e for e in events if e['event'] in ('MUTATION','MUTATION_NO_OP')]
  final=next((e for e in reversed(events)if e.get('event')=='FINAL_MODEL'),{})
  checkpoint=report.get('status')=='PRESERVED_VERIFIED_TRAIN_ANCHOR_NOT_FINAL_REFIT'and not final
  context=self._selection_context()
  model=getattr(self,'model_',None);trials=[e for e in events if e.get('event')=='OPTUNA_COMPLETE'];decision=next((e for e in reversed(events)if e.get('event')=='NUMERIC_SELECTION'),None)
  screening=next((e for e in events if e['event']=='SCREEN_COMPLETED'),{})
  selected_branch=next((e for e in reversed(events) if e['event']=='SINGLE_FINAL_PARENT_SELECTED'),None)
  accepted_depth=0;second_trained=False
  for event,parent_depth,retained,retained_depth in mutation_lineage(events if fitted else ()):
   if selected_branch is None or retained==selected_branch['model_sha256']:accepted_depth=max(accepted_depth,retained_depth)
   second_trained|=parent_depth>=1 and event.get('child_sha256')is not None
  return dict(estimator=type(self).__name__,state='fitted'if fitted else'unfitted',fit_status=report.get('status'),retained_parent=copy.deepcopy(report.get('retained_parent')), task=getattr(self,'task_',None),family=getattr(model,'family',None),program=model.genome.to_dict()if fitted else None,
   initial_family=screening.get('parent'),screened_families=copy.deepcopy(screening.get('losses',{})),applicable_families=copy.deepcopy(report.get('resolved_controls',{}).get('families')),
   accepted_lineage_depth=accepted_depth,second_generation_candidate_trained=second_trained,second_generation_retained=accepted_depth>=2,
   lineage_scope='Structural SEARCH lineage before final numerical tuning/refit',generation_count_scope='generations_observed counts mutation-attempt ordinals, not accepted lineage depth',
   diagnostic_unavailable=copy.deepcopy(report.get('diagnostic_unavailable')),
   final_scalar_trees=sum(len(m.trees)for m in model.models)if fitted else None,generations_observed=len({e['generation']for e in mutations}),mutations_proposed=len(mutations),mutations_accepted=sum(e.get('decision')=='ACCEPT'for e in mutations),mutations_rolled_back=sum(e.get('decision')=='ROLLBACK'for e in mutations),NO_OP=sum(e.get('decision')=='NO_OP' or e['event']=='MUTATION_NO_OP' for e in mutations),
   Optuna_trials=len(trials),Optuna_outcome=decision['reason']if decision else'CHECKPOINT_BEFORE_NUMERIC_SELECTION'if checkpoint else'NOT_RECORDED_IN_HISTORICAL_REPORT'if fitted else'NOT_RUN',selection_metric=('MSE'if self.task_=='regression'else'log-loss') if fitted else None,SEARCH_loss=context['active_model_SEARCH_loss']if checkpoint else final.get('SEARCH_primary_before_refit'),SEARCH_is_independent_TEST=False,independent_TEST='Not supplied by fit. External evaluation is never used for selection.',total_seconds=report.get('seconds'),stop_reason=report.get('structural_stop_reason'),data_roles=self._data_roles(events,final),**context)
 @staticmethod
 def _data_roles(events,final):
  return dict(TRAIN=dict(rows=final.get('selection_TRAIN_rows'),final_refit_rows=final.get('final_fit_source_rows')),
   OOF=dict(purpose='TRAIN-only diagnosis; consult per-parent evidence scope',independent_TEST=False,diagnoses=[dict(parent=e['parent_sha256'],loss=e['OOF_primary'],scope=e.get('OOF_scope','NOT_RECORDED_IN_HISTORICAL_RECEIPT'),whole_adaptive_procedure_OOF=e.get('whole_adaptive_procedure_OOF')) for e in events if e['event']=='DIAGNOSIS']),
   SEARCH=dict(purpose='Internal model selection',rows=final.get('SEARCH_rows'),loss_before_refit=final.get('SEARCH_primary_before_refit')),
   VALIDATION=dict(purpose='The internal holdout used for SEARCH',separate_from_SEARCH=False),
   TEST=dict(purpose='Independent evaluation',supplied_to_fit=False,loss=None))
 def __repr__(self):
  s=self.summary();return f'{type(self).__name__}(state={s["state"]!r}, fit_status={s["fit_status"]!r}, task={s["task"]!r}, family={s["family"]!r}, trees={s["final_scalar_trees"]!r}, accepted={s["mutations_accepted"]}, SEARCH_selection_loss={s["SEARCH_loss"]!r}, active_training_role={s["active_training_role"]!r})'
 def _repr_html_(self):return table(type(self).__name__,self.summary())
 def show_algorithm(self):
  v=self.get_recipe();return AlgorithmView(dict(program=v['program'],parameters=v['parameters'],preprocessing=v['preprocessing'],scope='Frozen selected learning program;inference weights are separate'))
 def get_search_report(self):
  report=self.report();summary=self.summary()
  overview={key:summary[key] for key in ('initial_family','screened_families','applicable_families','data_roles','SEARCH_loss','Optuna_outcome','stop_reason','total_seconds','final_scalar_trees')}
  overview['research_scalar_trees']=self.cost_report()['completed_scalar_trees']
  overview.update(self._selection_context())
  if report.get('experimental_introspection') is not None:
   overview['experimental_introspection']=copy.deepcopy(report['experimental_introspection'])
  return SearchReport(report,overview=overview)
 def get_mutation_evidence(self):
  if not hasattr(self,'model_'):raise RuntimeError('Not fitted')
  return copy.deepcopy([e for e in self.report_.get('events',[])if e['event']in('INITIAL_PROGRAM','MUTATION_EVIDENCE','MUTATION_NO_OP','MUTATION_AUDIT')])
 def get_numeric_report(self,*,attempt=False):
  source=getattr(self,'last_attempt_',None) if attempt else getattr(self,'report_',None)
  if source is None:raise RuntimeError('No fit attempt recorded' if attempt else 'Not fitted')
  events=copy.deepcopy([e for e in source.get('events',[])if e['event']in('PROGRAM_FROZEN','NUMERIC_BASELINE','OPTUNA_ASK','OPTUNA_COMPLETE','NUMERIC_SELECTION','FIT_STOPPED')])
  trials=[{key:e[key] for key in ('number','SEARCH','parameters')} for e in events if e['event']=='OPTUNA_COMPLETE']
  best=min(trials,key=lambda e:(e['SEARCH'],e['number'])) if trials else None
  selection=next((e for e in reversed(events) if e['event']=='NUMERIC_SELECTION'),{})
  asked={e['number'] for e in events if e['event']=='OPTUNA_ASK'};planned=source.get('resolved_controls',{}).get('trials')
  status=source.get('status');reason=selection.get('reason','FIT_STOPPED_BEFORE_NUMERIC_SELECTION' if status=='STOPPED_NO_RETRY' else 'CHECKPOINT_BEFORE_NUMERIC_SELECTION'if status=='PRESERVED_VERIFIED_TRAIN_ANCHOR_NOT_FINAL_REFIT'else 'Historical selection decision not fully recorded')
  missing_results=sorted(asked-{e['number'] for e in trials})
  retained=next((trial for trial in trials if trial['parameters']==selection.get('retained_parameters')
                 and trial['SEARCH']==selection.get('retained_SEARCH')), None) if selection.get('retained_SEARCH') is not None and selection.get('baseline_SEARCH') is not None and selection['retained_SEARCH']<selection['baseline_SEARCH'] else None
  outcomes=[dict(**trial, outcome='RETAINED' if trial is retained else 'COMPLETED_NOT_RETAINED'
                 if selection else 'COMPLETED_SELECTION_UNAVAILABLE') for trial in trials]
  outcomes.extend(dict(number=number, outcome='NO_RECORDED_RESULT') for number in missing_results)
  return NumericReport(dict(events=events,trials=trials,best_trial=best,trials_asked=len(asked),trials_planned=planned,
   trial_outcomes=sorted(outcomes,key=lambda trial:trial['number']),
   fit_status=status,trials_not_started=max(0,planned-len(asked)) if planned is not None else None,trial_numbers_without_result=missing_results,
   baseline_parameters=selection.get('baseline_parameters'),baseline_SEARCH=selection.get('baseline_SEARCH'),
   retained_parameters=selection.get('retained_parameters'),retained_SEARCH=selection.get('retained_SEARCH'),
   active_model_parameters=copy.deepcopy(getattr(self,'best_params_',None)),decision_reason=reason,
   metric_scope='SEARCH selection. Independent generalization is unmeasured.'))
 def export_report(self,path):
  from .artifact_paths import local_artifact_path
  path=local_artifact_path(path)
  from .persistence import atomic_text,read_regular_bytes
  body=dict(schema='MORPHTREE_RESEARCH_REPORT_C40',summary=self.summary(),search=self.report(),mutation_evidence=self.get_mutation_evidence(),numeric=self.get_numeric_report(),algorithm=self.get_recipe())
  raw=json.dumps(body,sort_keys=True,allow_nan=False,indent=2)+'\n'
  if len(raw.encode('utf8'))>32*1024**2:raise MemoryError('Bounded report export')
  res=self._serialization_resources('Report export');res.reserve(len(raw.encode('utf8'))*4,'Report export workspace');atomic_text(Path(path),raw);actual=read_regular_bytes(path,32*1024**2)
  if actual!=raw.encode('utf8'):raise IOError('Exported report verification failed')
  return ExportResult('VERIFIED',str(Path(path).absolute()),self.best_family_,'json',(),False,hashlib.sha256(actual).hexdigest(),('Report only;not executable training or independent TEST evidence',))
 def evaluate(self,X,y):
  import numpy as np
  from .source_markers import controlled_source
  if controlled_source(y):raise ValueError('Controlled sources cannot use ordinary evaluation')
  if isinstance(y,(str,bytes,dict)) or getattr(y,'ndim',1)!=1 or not hasattr(y,'__len__'):
   raise ValueError('Nonempty aligned external targets')
  if getattr(self,'task_',None) in ('binary','multiclass'):
   metrics=_classification_metrics(self,X,y)
  else:
   pred=self.predict(X)
   if len(y)!=len(pred) or not len(y):raise ValueError('Nonempty aligned external targets')
   targets=np.asarray(y,dtype=float)
   if targets.shape!=pred.shape:raise ValueError('Nonempty aligned external scalar targets')
   with np.errstate(over='ignore',invalid='ignore'):
    error=targets-pred
   if not np.isfinite(error).all():raise ValueError('Finite regression evaluation residuals required')
   absolute=np.abs(error)
   scale=float(absolute.max())
   if scale:
    normalized=absolute/scale
    mae=scale*float(np.mean(normalized))
    rmse=scale*math.sqrt(float(np.mean(normalized**2)))
   else:
    mae=rmse=0.
   mse=rmse*rmse
   if not math.isfinite(mse):raise ArithmeticError('MSE outside floating-point range')
   metrics=dict(MSE=mse,RMSE=rmse,MAE=mae,R2=float(_score_prediction(self,pred,y)))
  return EvaluationReport(dict(role='USER_SUPPLIED_EXTERNAL',independence_verified=False,used_for_selection=False,metrics=metrics))
