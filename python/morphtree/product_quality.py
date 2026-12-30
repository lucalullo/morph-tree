"""Readable views preserve every original receipt;no training or policy changes."""
import copy,hashlib,html,json,math,sys
from array import array
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from sys import float_info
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
 update_prediction_identity(digest,values,task,check)
 return digest.hexdigest()

def update_prediction_identity(digest,values,task,check):
 for start in range(0,len(values),4096):
  check();rows=values[start:start+4096]
  scalars=(v for row in rows for v in row) if task=='multiclass' else iter(rows)
  digest.update(array('d',(0. if value==0. else value for value in scalars)))

def structural_decision(parent_loss,child_loss,parent_prediction,child_prediction):
 if not math.isfinite(parent_loss) or not math.isfinite(child_loss):
  raise ValueError('Finite paired SEARCH losses required')
 margin=1e-4*max(1.,abs(parent_loss))
 if parent_prediction==child_prediction:
  if parent_loss!=child_loss:raise ValueError('Identical SEARCH outputs returned different paired losses')
  return 'ROLLBACK','IDENTICAL_PREDICTIONS_ON_PAIRED_SEARCH',margin
 if child_loss<parent_loss-margin:return 'ACCEPT','SEARCH_IMPROVEMENT_EXCEEDS_MARGIN',margin
 return 'ROLLBACK','SEARCH_LOSS_INCREASED' if child_loss>parent_loss else 'SEARCH_IMPROVEMENT_WITHIN_MARGIN',margin
_DISPLAY_TERMS = {'oof':'OOF', 'search':'SEARCH', 'test':'TEST', 'train':'TRAIN',
                  'sha256':'SHA-256', 'optuna':'Optuna', 'mse':'MSE', 'rmse':'RMSE',
                  'mae':'MAE', 'auc':'AUC', 'cpu':'CPU', 'ram':'RAM', 'r2':'R²'}
_DISPLAY_STATES = {
 'ACCEPT': 'Accepted',
 'COMPLETED': 'Completed',
 'HISTORICAL_MODEL_LOADED': 'Historical model loaded',
 'NO_OP': 'No change',
 'REJECTED': 'Rejected',
 'ROLLBACK': 'Rolled back',
 'NOT_RUN': 'Not run',
 'USE_REFIT': 'Use refitted weights',
 'KEEP_TRAIN': 'Keep TRAIN weights',
 'TRAIN_FULL': 'Full training set (TRAIN_FULL)',
 'MUTATION_ATTEMPT_LIMIT': 'Mutation attempt limit reached',
 'STRUCTURAL_SEARCH_DISABLED': 'Structural search disabled',
 'NO_UNTRIED_ELIGIBLE_OPERATOR': 'All eligible operators tried',
 'ALL_REMAINING_OPERATORS_PROVED_INACTIVE': 'No active operators left',
 'FROZEN_PROGRAM_TRAINING_COMPLETE': 'Fixed program training completed',
 'PLANNED_SEARCH_COMPLETE': 'Planned search completed',
 'LOCAL_RESOURCE_STOP_PARENT_RETAINED': 'Resource limit reached, parent retained',
 'VALID_PARENT_RETAINED': 'Verified parent retained',
 'STOPPED_NO_RETRY': 'Stopped without retry',
 'PRESERVED_VERIFIED_TRAIN_ANCHOR_NOT_FINAL_REFIT': 'Verified TRAIN checkpoint retained before final refit',
 'OPTUNA_IMPROVED': 'Optuna improved SEARCH loss',
 'OPTUNA_STOPPED_BINARY_AUC_FLOOR': 'Optuna stopped at the binary SEARCH ROC-AUC optimum',
 'OPTUNA_STOPPED_MAE_REPRESENTED_FLOOR': 'Optuna stopped at zero represented SEARCH MAE',
 'OPTUNA_CALLBACKS_COMPLETE': 'Optuna completed',
 'OPTUNA_COMPLETED_NO_IMPROVEMENT_PREVIOUS_CONFIGURATION_RETAINED':
     'Optuna completed. The previous configuration was retained.',
}

_REPORT_LABELS = {
 'active_model_SEARCH_loss': 'SEARCH loss of active weights',
 'active_training_role': 'Training data for active weights',
 'SEARCH_loss': 'Internal SEARCH loss',
 'SEARCH_is_independent_TEST': 'SEARCH is an independent test',
 'SEARCH_loss_applies_to_active_model': 'SEARCH loss applies to active weights',
 'total_seconds': 'Total time (s)',
 'final_scalar_trees': 'Final scalar trees',
 'mutations_accepted': 'Accepted mutations',
 'Optuna_outcome': 'Numerical tuning',
}

def _display_label(key):
 if key in _REPORT_LABELS:
  return _REPORT_LABELS[key]
 words = str(key).replace('_',' ').split()
 label = ' '.join(_DISPLAY_TERMS.get(word.lower(),word.lower()) for word in words)
 return label[:1].upper()+label[1:]

def _display_value(value):
 if value is None:
  return 'Not recorded'
 if type(value) is bool:
  return 'Yes' if value else 'No'
 if type(value) is float:
  return format(value, '.6g')
 if type(value) is str:
  return _DISPLAY_STATES.get(value,value)
 return str(value)

def _display_cell(value):
 if isinstance(value, (dict,list,tuple)):
  if not value:
   return 'None'
  noun = 'field' if isinstance(value,dict) else 'item'
  count = len(value)
  detail = f'{count} {noun}' + ('s' if count!=1 else '')
  technical = json.dumps(value,ensure_ascii=False,indent=2,default=str)
  return '<details><summary>'+detail+'</summary><pre style="max-height:24em;overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere">'+html.escape(technical)+'</pre></details>'
 return html.escape(_display_value(value))

def _model_section(title, rows, *, standalone=False):
 """A native caption labels the table even when displayed outside a notebook."""
 label = html.escape(title)
 if standalone:
  caption = f'<caption><h2>{label}</h2></caption>'
  table_style = header_style = data_style = ''
 else:
  caption = (f'<caption style="caption-side:top;text-align:left;color:inherit;'
             f'font-size:1.04em;font-weight:650;padding:.55em 0">{label}</caption>')
  table_style = ' style="width:100%;table-layout:fixed;border-collapse:collapse"'
  cell = 'text-align:left;padding:.43em .65em;vertical-align:top;overflow-wrap:anywhere;border-bottom:1px solid rgba(127,127,127,.23)'
  header_style = f' style="{cell};width:39%"'
  data_style = f' style="{cell};font-variant-numeric:tabular-nums"'
 items = ''.join(
     f'<tr><th scope="row"{header_style}>{html.escape(label)}</th>'
     f'<td{data_style}>{_display_cell(value)}</td></tr>'
     for label, value in rows
 )
 return f'<table{table_style}>{caption}<tbody>{items}</tbody></table>'

def _details(title, content):
 return '<details style="margin:.55em 0;padding:.3em .55em;border:1px solid rgba(127,127,127,.28);border-radius:5px"><summary style="cursor:pointer;font-weight:600">'+html.escape(title)+'</summary>'+content+'</details>'

def table(title, values, *, standalone=False):
 rows = ((_display_label(key), value) for key, value in values.items())
 return _model_section(title, rows, standalone=standalone)

def _text_report(title,values):
 return title+'\n'+'\n'.join(
     _display_label(key)+': '+_display_value(value) for key,value in values.items())

def _progress_message(level, event, fields):
 """Present only recorded lifecycle events, never estimate remaining work."""
 if level == 0:return None
 if event == 'CALL_STARTED':return 'Starting '+fields['requested_task']+' fit'
 if event == 'INPUT_PREPARED':return f"Input prepared: {fields['rows']} rows, {fields['features']} features"
 if event == 'SCREEN_COMPLETED':return 'Family screening completed; selected '+fields['parent']+' on internal SEARCH'
 if event == 'PROGRAM_FROZEN':return 'Learning program frozen'
 if event == 'NUMERIC_BASELINE':return 'Numerical baseline recorded on internal SEARCH'
 if event == 'NUMERIC_SELECTION':return 'Numerical selection recorded on internal SEARCH'
 if event == 'FINAL_MODEL':return 'Final model weights recorded ('+('TRAIN_FULL' if fields['refit_full'] else 'TRAIN')+'); final validation follows'
 if event == 'FIT_STOPPED':return 'Resource stop recorded; evaluating retained parent'
 if event == 'TERMINAL':
  status=fields['status'];messages={
   'COMPLETED':'Fit completed; independent TEST was not evaluated',
   'DISCOVERY_COMPLETED':'Program discovery completed',
   'VALID_PARENT_RETAINED':'Requested fit stopped; verified TRAIN parent retained',
   'STOPPED_NO_RETRY':'Fit stopped; no retry attempted',
  }
  message=messages.get(status,'Fit ended with status '+str(status))
  if fields.get('checkpoint_warning'):message+='; checkpoint not written'
  return message
 if level < 2:return None
 if event == 'TEMPORARY_PARENT_BRANCH_STARTED':return 'Evaluating temporary '+fields['family']+' branch'
 if event in ('MUTATION_AUDIT','MUTATION_EQUIVALENCE'):
  decision=fields['decision']
  suffix=' (equivalent by row support; no new fit)' if event=='MUTATION_EQUIVALENCE' else ''
  return f"Mutation attempt {fields['generation']+1}: {_display_value(decision)}"+suffix
 if event == 'OPTUNA_COMPLETE':return f"Optuna trial {fields['number']} completed; internal SEARCH loss {_display_value(fields['SEARCH'])}"
 if event == 'REFIT_COMPARISON':return 'Refit guard comparison recorded'
 return None

def emit_fit_progress(level, event, fields):
 """Explicit opt-in stderr notices; no changes to loggers or receipt values."""
 try:
  message=_progress_message(level,event,fields)
  if message is not None:sys.stderr.write('[MorphTree] '+message+'\n')
 except Exception:
  # A closed notebook/stream must not change the result of a learning call.
  pass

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
@dataclass(frozen=True)
class SaveResult:
 """Description of the bytes successfully published by this save operation."""
 status:str
 path:str
 format:str
 schema:str
 serialized_variants:tuple
 selected_variant:str
 sha256:str
 size_bytes:int
 def _repr_html_(self):return table('MorphTree saved model',self.__dict__)
class SearchReport(dict):
 """dict-compatible view:keys,values,equality and JSON serialization unchanged."""
 def __init__(self,values,*,overview=None):
  super().__init__(values);self._overview=overview or {}
 def __repr__(self):return f'MorphTree SearchReport(status={self.get("status","not recorded")!r}, events={len(self.get("events",[]))}; dictionary access preserves all technical fields)'
 def _repr_html_(self):return table('MorphTree search report',dict(status=self.get('status','not recorded'),events=len(self.get('events',[])),**self._overview,technical_data='Use dict(report) or JSON to inspect every original field'))
class AlgorithmView(dict):
 def _values(self):
  p=self['program'];return dict(family=p['family'],task=p['task'],**p['genome'],parameters=self['parameters'],scope=self['scope'])
 def __repr__(self):return _text_report('MorphTree frozen learning program',self._values())
 def _repr_html_(self):return table('MorphTree frozen learning program',self._values())
class NumericReport(SearchReport):
 def _values(self):
  best=self['best_trial'];reason=self['decision_reason']
  return dict(outcome=reason,fit_status=self['fit_status'],trials_planned=self['trials_planned'],
   trials_admitted=self.get('trials_admitted'),trials_excluded_by_admission=self.get('trials_excluded_by_admission'),
   trials_completed=len(self['trials']),trials_asked=self['trials_asked'],admitted_trials_not_started=self.get('admitted_trials_not_started'),
   trial_numbers_without_result=self['trial_numbers_without_result'],best_Optuna_trial=None if best is None else best['number'],best_Optuna_SEARCH=None if best is None else best['SEARCH'],best_Optuna_parameters=None if best is None else best['parameters'],baseline_SEARCH=self['baseline_SEARCH'],retained_SEARCH=self['retained_SEARCH'],retained_parameters=self['retained_parameters'],active_model_parameters=self['active_model_parameters'],metric_scope=self['metric_scope'])
 def __repr__(self):return _text_report('MorphTree final numerical selection',self._values())
 def _repr_html_(self):
  details=''.join(table('Trial '+str(e['number']),dict(outcome=e['outcome'],SEARCH=e.get('SEARCH'),parameters=e.get('parameters')))
      for e in self['trial_outcomes'])
  return table('MorphTree final numerical selection',self._values())+(_details('Trial details',details) if details else '')
class MutationHistory(list):
 def __repr__(self):
  overview=['MorphTree mutation history ('+str(len(self))+' recorded attempts; internal SEARCH only)']
  for row in self[:20]:
   attempt = row['generation'] + 1 if type(row.get('generation')) is int else '?'
   overview.append(f"  Attempt {attempt}: {_display_value(row.get('decision'))} - {_display_value(row.get('operator'))}")
  if len(self)>20:overview.append('  ... use list(history) for all recorded attempts')
  return '\n'.join(overview)
 def _repr_html_(self):
  sections = ['<p>Mutation comparisons use internal SEARCH. Independent generalization requires separate evidence.</p>']
  for row in self:
   receipt = row.get('structural_evidence') or row
   comparison = receipt.get('comparison') or {}
   state = 'Historical attribution unavailable'
   if receipt.get('event') == 'MUTATION_AUDIT':
    state = {
     'NO_OP': 'Child trained without a structural change' if receipt.get('child_model_sha256') else 'Equivalent before training',
     'ACCEPT': 'Structural acceptance on SEARCH',
     'ROLLBACK': 'Rolled back after SEARCH',
     'REJECTED': 'Rejected comparison',
    }.get(row.get('decision'), 'Unverified decision')
    if receipt.get('reason') == 'IDENTICAL_PREDICTIONS_ON_PAIRED_SEARCH':
     state = 'Identical predictions on SEARCH'
   elif receipt.get('event') == 'MUTATION_EQUIVALENCE':
    state = 'Equivalent by row support; no descendant trained'
   title = 'Mutation '+str(row['generation']+1)
   sections.append(_details(title+' - '+_display_value(row.get('decision')),table(title,dict(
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
      decision=row.get('decision'), reason=row.get('reason')))))
  return ''.join(sections)
class EvaluationReport(dict):
 def __repr__(self):return _text_report('External evaluation (independence unverified)',self['metrics'])
 def _repr_html_(self):return table('External evaluation (independence unverified)',self['metrics'])


def _binary_auc(positive, scores, check=None):
 """Mann–Whitney AUC with half credit for tied scores."""
 import numpy as np

 n = len(positive)
 positives = int(np.count_nonzero(positive))
 if positives == 0 or positives == n:
  return None
 if check is not None:check()
 order = np.argsort(scores, kind='stable')
 ordered_scores = scores[order]
 starts = np.r_[0, np.flatnonzero(ordered_scores[1:] != ordered_scores[:-1]) + 1]
 ends = np.r_[starts[1:], n]
 if len(starts) * 2 <= n:
  # The prefix of group positives equals the old row prefix at each group start.
  group_positive = np.add.reduceat(positive[order], starts, dtype=np.int64)
  earlier_negative = starts - np.r_[0, np.cumsum(group_positive[:-1], dtype=np.int64)]
 else:
  cumulative = np.r_[0, np.cumsum(positive[order], dtype=np.int64)]
  group_positive = cumulative[ends] - cumulative[starts]
  earlier_negative = starts - cumulative[starts]
 group_negative = ends - starts - group_positive
 wins = np.sum(group_positive * (earlier_negative + .5 * group_negative))
 if check is not None:check()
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
def _regression_targets(y,n,resources):
        from .scalable_data import scalar
        resources.reserve(n*8,'Compact scoring targets')
        targets=array('d')
        for raw in islice(iter(y),n+1):
            if len(targets)%4096==0:resources.check()
            if len(targets)>=n:raise ValueError('Score target iterator/length mismatch')
            value=scalar(raw)
            if value is None:raise ValueError('Missing score targets are unsupported')
            if type(value) not in (int,float):raise ValueError('Regression score requires finite numeric targets')
            targets.append(value)
        if len(targets)!=n:raise ValueError('Score target iterator/length mismatch')
        return targets


def _score_prediction(self,prediction,y):
        # Exact existing score arithmetic/validation, using an already computed prediction.
        from .source_markers import controlled_source
        from .scalable_target import label_scalar
        from .resource_plan import inference_seconds
        self._ordinary_context_guard()
        if controlled_source(y):raise ValueError('Controlled sources cannot use ordinary scoring')
        from .scalable import _reject_masked
        _reject_masked(y)
        if isinstance(y,(str,bytes,dict)) or getattr(y,'ndim',1)!=1 or not hasattr(y,'__len__'):
            raise ValueError('score requires nonempty aligned scalar targets')
        n=len(prediction)
        if not n or len(y)!=n:raise ValueError('score requires nonempty aligned scalar targets')
        res=self._resources()
        if self.time_budget=='auto':res.configure_time(inference_seconds(n,1,0,0))
        if self.task=='regression':
            return _regression_r2(prediction,_regression_targets(y,n,res),res)
        correct=0;count=0
        for raw in y:
            if count%4096==0:res.check()
            if count>=n:raise ValueError('Score target iterator/length mismatch')
            value=label_scalar(raw)
            if value is None:raise ValueError('Missing score targets are unsupported')
            predicted=prediction[count]
            correct+=value==(predicted.item() if hasattr(predicted,'item') else predicted)
            count+=1
        if count!=n:raise ValueError('Score target iterator/length mismatch')
        return correct/n


def _regression_r2(prediction,targets,res):
    try:
        return _scaled_regression_r2(prediction,targets,res)
    except ArithmeticError:
        # A finite coefficient can survive rounding or overflow in its intermediates.
        return _exact_regression_r2(prediction,targets,res)


def _exact_regression_r2(prediction, targets, res):
    from fractions import Fraction

    def units(value):
        numerator, denominator = value.as_integer_ratio()
        return numerator << (1075 - denominator.bit_length())

    total = squares = error = 0
    n = len(targets)
    for index, (target, predicted) in enumerate(zip(targets, prediction, strict=True)):
        if index % 4096 == 0:
            res.check()
        actual = units(target)
        residual = actual - units(predicted.item())
        total += actual
        squares += actual * actual
        error += residual * residual
    dispersion = n * squares - total * total
    if not dispersion:
        return 0. if error else 1.
    try:
        return float(Fraction(dispersion - n * error, dispersion))
    except OverflowError as exc:
        raise ArithmeticError('R2 outside floating-point range') from exc


def _scaled_regression_r2(prediction,targets,res):
        n=len(targets)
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
        if min(error_scale, spread_scale) < float_info.min:
            raise ArithmeticError('R2 requires exact accumulation at subnormal scale')
        error=error_scale*math.sqrt(math.fsum((value/error_scale)**2 for value in residuals())/n)
        spread=spread_scale*math.sqrt(math.fsum((value/spread_scale)**2 for value in centered())/n)
        if min(error, spread) < float_info.min:
            raise ArithmeticError('R2 RMS rounded at subnormal scale')
        # Rounding the mean by a single ulp can swamp the variance of
        # tightly clustered targets. Use the existing exact accumulator
        # when this term can exceed roundoff in the squared spread.
        if spread <= abs(mean)*math.sqrt(float_info.epsilon):
            raise ArithmeticError('R2 requires exact centering near a large offset')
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
  from .scalable_receipts import selection_loss_name

  fitted=hasattr(self,'model_');report=getattr(self,'report_',{});events=report.get('events',[])
  mutations=[e for e in events if e['event'] in ('MUTATION_AUDIT','MUTATION_EQUIVALENCE')] or [e for e in events if e['event'] in ('MUTATION','MUTATION_NO_OP')]
  final=next((e for e in reversed(events)if e.get('event')=='FINAL_MODEL'),{})
  checkpoint=report.get('status')=='PRESERVED_VERIFIED_TRAIN_ANCHOR_NOT_FINAL_REFIT'and not final
  context=self._selection_context()
  model=getattr(self,'model_',None);trials=[e for e in events if e.get('event')=='OPTUNA_COMPLETE'];decision=next((e for e in reversed(events)if e.get('event')=='NUMERIC_SELECTION'),None)
  screening=next((e for e in events if e['event']=='SCREEN_COMPLETED'),{})
  fixed=report.get('scope')=='FIXED_PROGRAM_TRAINING'
  if decision:
   optuna_outcome=decision['reason']
  elif checkpoint:
   optuna_outcome='CHECKPOINT_BEFORE_NUMERIC_SELECTION'
  elif fixed or not fitted:
   optuna_outcome='NOT_RUN'
  else:
   optuna_outcome='NOT_RECORDED_IN_HISTORICAL_REPORT'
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
   Optuna_trials=len(trials),Optuna_outcome=optuna_outcome,
   selection_metric=selection_loss_name(self.task_,report.get('selection_metric','auto')) if fitted else None,
   SEARCH_loss=context['active_model_SEARCH_loss']if checkpoint else final.get('SEARCH_primary_before_refit'),
   SEARCH_is_independent_TEST=False,independent_TEST='Not supplied by fit. External evaluation is never used for selection.',
   total_seconds=report.get('seconds'),stop_reason=report.get('stop_reason') if fixed else report.get('structural_stop_reason'),
   data_roles=self._data_roles(events,final),**context)
 @staticmethod
 def _data_roles(events,final):
  refit=final.get('refit_full');fit_rows=final.get('final_fit_source_rows')
  fit_role='TRAIN_FULL' if refit is True else 'TRAIN' if refit is False else None
  refit_rows=fit_rows if refit is True else 0 if refit is False else None
  roles=dict(TRAIN=dict(rows=final.get('selection_TRAIN_rows'),final_fit_source_rows=fit_rows,
   final_fit_source_role=fit_role,final_refit_rows=refit_rows),
   OOF=dict(purpose='TRAIN-only diagnosis; consult per-parent evidence scope',independent_TEST=False,diagnoses=[dict(parent=e['parent_sha256'],loss=e['OOF_primary'],scope=e.get('OOF_scope','NOT_RECORDED_IN_HISTORICAL_RECEIPT'),whole_adaptive_procedure_OOF=e.get('whole_adaptive_procedure_OOF')) for e in events if e['event']=='DIAGNOSIS']),
   SEARCH=dict(purpose='Internal model selection',rows=final.get('SEARCH_rows'),loss_before_refit=final.get('SEARCH_primary_before_refit')),
   VALIDATION=dict(purpose='The internal holdout used for SEARCH',separate_from_SEARCH=False),
   TEST=dict(purpose='Independent evaluation',supplied_to_fit=False,loss=None))
  if 'outside_selection_rows' in final:
   roles['SOURCE_OUTSIDE_SELECTION']=dict(rows=final['outside_selection_rows'],
    purpose='Input rows outside TRAIN and SEARCH', excluded_from_refit_rows=final.get('excluded_diagnostic_rows'))
  return roles
 def __repr__(self):
  s=self.summary();return f'{type(self).__name__}(state={s["state"]!r}, fit_status={s["fit_status"]!r}, task={s["task"]!r}, family={s["family"]!r}, trees={s["final_scalar_trees"]!r}, accepted={s["mutations_accepted"]}, SEARCH_selection_loss={s["SEARCH_loss"]!r}, active_training_role={s["active_training_role"]!r})'
 def set_html_display(self, enabled):
  """Control notebook rich display for this instance, independently of verbosity."""
  if type(enabled) is not bool:
   raise TypeError('enabled must be a bool')
  self._html_display_enabled = enabled
  return self

 def _model_html(self, title):
  if not getattr(self, '_html_display_enabled', True):
   return None
  summary = self.summary()
  role = summary['active_training_role']
  scope = {'TRAIN': 'TRAIN weights (before full refit)',
           'TRAIN_FULL': 'TRAIN_FULL weights (after refit)'}.get(role, role)
  sections = [
   _model_section('Model status and configuration', (
    ('State', summary['state']), ('Fit status', summary['fit_status']),
    ('Task', summary['task']), ('Family', summary['family']),
    ('Active weights', scope), ('Final scalar trees', summary['final_scalar_trees']),
   )),
  ]
  if summary['state'] == 'fitted':
   roles = summary['data_roles']
   costs = self.cost_report()
   resources = costs.get('observed_resources', {})
   rss = resources.get('sampled_peak_RSS_bytes')
   commit = resources.get('sampled_peak_private_commit_bytes')
   model = getattr(self, 'model_', None)
   parameters = vars(model.params) if model is not None else (self.best_params_ or {})
   diagnoses = roles['OOF']['diagnoses']
   sections += [
    _model_section('Dataset and data roles', (
     ('TRAIN rows', roles['TRAIN']['rows']), ('SEARCH rows', roles['SEARCH']['rows']),
     ('OOF diagnoses (within TRAIN)', None if diagnoses is None else len(diagnoses)),
     ('Independent TEST', 'Not evaluated by fit()'),
     ('Rows used to fit final weights', roles['TRAIN']['final_fit_source_rows']),
    )),
    _model_section('Structural evolution', (
     ('Initial family', summary['initial_family']),
     ('Mutation proposals', summary['mutations_proposed']),
     ('Accepted', summary['mutations_accepted']), ('Rolled back', summary['mutations_rolled_back']),
     ('Accepted lineage depth', summary['accepted_lineage_depth']),
     ('Stop reason', summary['stop_reason']),
    )),
    _model_section('Numerical optimization', (
     ('Completed Optuna trials', summary['Optuna_trials']),
     ('Outcome', summary['Optuna_outcome']),
     ('Final estimators', parameters.get('n_estimators')), ('Final learning rate', parameters.get('learning_rate')),
    )),
    _model_section('Performance', (
     ('Loss metric', summary['selection_metric']),
     ('Internal SEARCH loss (before full refit)', summary['SEARCH_loss']),
     ('SEARCH loss of active weights', summary['active_model_SEARCH_loss']),
     ('Refit guard decision', summary['refit_decision']),
    )),
    _model_section('Computational resources', (
     ('Total fit time (s)', costs.get('total_fit_seconds', summary['total_seconds'])),
     ('Fit process CPU (s)', costs.get('total_fit_process_cpu_seconds', summary.get('total_process_cpu_seconds'))),
     ('Sampled peak process RSS (MiB)', None if rss is None else rss / 1024**2),
     ('Sampled peak private commit (MiB)', None if commit is None else commit / 1024**2),
     ('Native fits', costs.get('native_fits')), ('OOF fits', costs.get('OOF_fits')),
     ('Completed scalar trees across all fits', costs.get('completed_scalar_trees')),
    )),
   ]
   # Keep status and actual metrics visible; put the longer audit views one
   # click away, using the same fields and full precision for machine access.
   sections=[sections[0],sections[4],_details('Training data and roles',sections[1]),
             _details('Evolution',sections[2]),_details('Numerical optimization',sections[3]),
             _details('Computational resources',sections[5])]
  return ('<div class="morphtree-summary" style="max-width:60em;padding:.75em 1em;border:1px solid rgba(127,127,127,.28);border-radius:8px;text-align:left"><h3 style="margin:0 0 .45em">'+html.escape(title)+'</h3>'
          +''.join(sections)
          +'<details><summary>Technical details</summary><p>Use <code>model.report()</code> '
           'for the full evidence and <code>model.cost_report()</code> for recorded resource usage.</p>'
           '</details></div>')

 def _repr_html_(self):
  return self._model_html(type(self).__name__)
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
  return copy.deepcopy([e for e in self.report_.get('events',[])if e['event']in('INITIAL_PROGRAM','MUTATION_EVIDENCE','MUTATION_NO_OP','MUTATION_AUDIT','MUTATION_EQUIVALENCE')])
 def get_numeric_report(self,*,attempt=False):
  source=getattr(self,'last_attempt_',None) if attempt else getattr(self,'report_',None)
  if source is None:raise RuntimeError('No fit attempt recorded' if attempt else 'Not fitted')
  events=copy.deepcopy([e for e in source.get('events',[])if e['event']in('PROGRAM_FROZEN','NUMERIC_BASELINE','OPTUNA_ASK','OPTUNA_COMPLETE','NUMERIC_SELECTION','FIT_STOPPED')])
  trials=[{key:e[key] for key in ('number','SEARCH','parameters')} for e in events if e['event']=='OPTUNA_COMPLETE']
  best=min(trials,key=lambda e:(e['SEARCH'],e['number'])) if trials else None
  selection=next((e for e in reversed(events) if e['event']=='NUMERIC_SELECTION'),{})
  asked={e['number'] for e in events if e['event']=='OPTUNA_ASK'};planned=source.get('resolved_controls',{}).get('trials')
  completed={e['number'] for e in trials};recorded_count=source.get('Optuna_trials')
  if type(recorded_count) is int:
   recorded_count-=sum(e['event']=='PIPELINE_PREVIEW' and e.get('step')=='OPTUNA_ASK' for e in source.get('events',()))
  if type(recorded_count) is int and recorded_count>=len(asked|completed):
   asked_count=recorded_count
  elif any(e['event']=='NUMERIC_BASELINE' for e in events) and completed<=asked:
   asked_count=len(asked)
  else:asked_count=None
  admission=source.get('numeric_receipt_capacity')
  feasibility=source.get('numeric_trial_feasibility',{})
  admitted=None
  if type(planned) is int and planned>=0:
   if selection.get('reason')=='ALL_NUMERIC_PARAMETERS_FIXED':admitted=0
   elif (isinstance(feasibility,dict) and feasibility.get('reason')=='INSUFFICIENT_MANDATORY_RECEIPT_CAPACITY'
         and asked_count==0):
    admitted=0
   elif admission is None:
    if not planned or any(e['event']=='NUMERIC_BASELINE' for e in events):admitted=planned
   elif (isinstance(admission,dict) and admission.get('schema')=='AUTOMATIC_BAG_NUMERIC_RECEIPT_CAPACITY_1'
         and admission.get('requested_trials')==planned and type(admission.get('trials')) is int
         and 0<=admission['trials']<=planned and type(admission.get('finalization_fits')) is bool
         and type(admission.get('domain_nonempty')) is bool):
    admitted=admission['trials'] if admission['finalization_fits'] and admission['domain_nonempty'] else 0
  status=source.get('status');reason=selection.get('reason','FIT_STOPPED_BEFORE_NUMERIC_SELECTION' if status=='STOPPED_NO_RETRY' else 'CHECKPOINT_BEFORE_NUMERIC_SELECTION'if status=='PRESERVED_VERIFIED_TRAIN_ANCHOR_NOT_FINAL_REFIT'else 'Historical selection decision not fully recorded')
  missing_results=sorted(asked-completed)
  retained=next((trial for trial in trials if trial['parameters']==selection.get('retained_parameters')
                 and trial['SEARCH']==selection.get('retained_SEARCH')), None) if selection.get('retained_SEARCH') is not None and selection.get('baseline_SEARCH') is not None and selection['retained_SEARCH']<selection['baseline_SEARCH'] else None
  outcomes=[dict(**trial, outcome='RETAINED' if trial is retained else 'COMPLETED_NOT_RETAINED'
                 if selection else 'COMPLETED_SELECTION_UNAVAILABLE') for trial in trials]
  outcomes.extend(dict(number=number, outcome='NO_RECORDED_RESULT') for number in missing_results)
  return NumericReport(dict(events=events,trials=trials,best_trial=best,trials_asked=asked_count,trials_planned=planned,
   trials_admitted=admitted,trials_excluded_by_admission=planned-admitted if admitted is not None else None,
   admitted_trials_not_started=admitted-asked_count if admitted is not None and asked_count is not None and asked_count<=admitted else None,
   trial_outcomes=sorted(outcomes,key=lambda trial:trial['number']),
   fit_status=status,trials_not_started=max(0,planned-asked_count) if planned is not None and asked_count is not None else None,
   trial_numbers_without_result=missing_results if asked_count==len(asked) and completed<=asked else None,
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
  from .scalable import _reject_masked
  _reject_masked(y)
  if isinstance(y,(str,bytes,dict)) or getattr(y,'ndim',1)!=1 or not hasattr(y,'__len__'):
   raise ValueError('Nonempty aligned external targets')
  if getattr(self,'task_',None) in ('binary','multiclass'):
   metrics=_classification_metrics(self,X,y)
  else:
   self._ordinary_context_guard()
   pred=self.predict(X)
   if len(y)!=len(pred) or not len(y):raise ValueError('Nonempty aligned external targets')
   resources=self._resources()
   resources.reserve(len(pred)*56,'Regression evaluation targets, predictions and residual buffers')
   targets=_regression_targets(y,len(pred),resources)
   with np.errstate(over='ignore',invalid='ignore'):
    error=np.frombuffer(targets,dtype=np.float64)-pred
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
   metrics=dict(MSE=mse,RMSE=rmse,MAE=mae,R2=float(_regression_r2(pred,targets,resources)))
  return EvaluationReport(dict(role='USER_SUPPLIED_EXTERNAL',independence_verified=False,used_for_selection=False,metrics=metrics))
