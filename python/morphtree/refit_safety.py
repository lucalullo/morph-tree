"""Experimental facade-only protection of an already selected TRAIN program.

The unchanged learner may find a worse geometry when re-run on all SOURCE.
This optional rule compares two genuine programs on the same SOURCE labels.
It makes no future-risk or statistical-significance claim, and changes neither
structural SEARCH nor the default full-refit behavior. It is not exported as
part of a standalone Family learner.
"""
from time import perf_counter
import math

POLICY='SOURCE_EMPIRICAL_REFIT_GUARD_1'

def recorded(report):
    return next((e['enabled']for e in reversed(report.get('events',()))if e['event']=='REFIT_POLICY'),False)

def configure(estimator,*,enabled=True):
    """Private opt-in; explicit False revokes the policy on a loaded snapshot."""
    if type(enabled)is not bool:raise ValueError('Explicit boolean refit-guard choice required')
    from .scalable import _Scalable
    if not isinstance(estimator,_Scalable):raise TypeError('Native facade required')
    estimator._research_refit_guard=enabled
    return estimator

def before_fit(estimator):
    choice=getattr(estimator,'_research_refit_guard',None)
    if choice is not None and type(choice)is not bool:raise ValueError('Typed private refit policy required')
    if recorded(getattr(estimator,'report_',{})) and estimator.refit_full and choice is None:
        raise ValueError('Saved guarded refit needs explicit configure(...,enabled=True/False) before a new full refit')
    if choice is not None:estimator._event('REFIT_POLICY',policy=POLICY,enabled=choice,experimental=True)

def choose(parent,candidate,table,labels,resources):
    """No training, no SEARCH selection, and no unknown future labels."""
    from .scalable import digest,risk,data_identity
    started=perf_counter()
    if (parent.task,parent.family,parent.genome,parent.params)!=(candidate.task,candidate.family,candidate.genome,candidate.params):
        raise ValueError('Refit comparison requires the same frozen learner and numerical parameters')
    if (parent.encoder.names!=candidate.encoder.names or
        [c['kind']for c in parent.encoder.columns]!=[c['kind']for c in candidate.encoder.columns]):
        raise ValueError('Refit comparison requires compatible feature schemas')
    resources.reserve(len(table)*8,'Paired refit source loss workspace')
    # Evaluate sequentially: never hold two full prediction matrices at once.
    parent_loss=risk(parent.task,labels,parent.probabilities(table,resources))
    candidate_loss=risk(candidate.task,labels,candidate.probabilities(table,resources))
    use_refit=candidate_loss<=parent_loss
    selected=candidate if use_refit else parent
    evidence=dict(policy=POLICY,decision='USE_REFIT'if use_refit else'KEEP_TRAIN',
        reason='SOURCE_LOSS_NOT_INCREASED_USE_REFIT'if use_refit else'SOURCE_LOSS_INCREASED_KEEP_TRAIN',
        TRAIN_parent_sha256=digest(parent.packet()),refit_candidate_sha256=digest(candidate.packet()),selected_model_sha256=digest(selected.packet()),
        source_identity=data_identity(table,labels,'TRAIN_FULL'),parent_loss=parent_loss,refit_loss=candidate_loss,
        metric='MSE'if parent.task=='regression'else'log-loss',seconds=perf_counter()-started)
    validate(evidence)
    return selected,evidence

def validate(value):
    if (value['policy']!=POLICY or value['metric']not in('MSE','log-loss')
        or type(value['seconds'])not in(int,float) or not math.isfinite(value['seconds']) or value['seconds']<0
        or any(type(value[k])not in(int,float)or not math.isfinite(value[k])or value[k]<0 for k in('parent_loss','refit_loss'))):
        raise ValueError('Finite same-source refit comparison required')
    for k in ('TRAIN_parent_sha256','refit_candidate_sha256','selected_model_sha256'):
        v=value[k]
        if type(v)is not str or len(v)!=64 or any(c not in '0123456789abcdef'for c in v):raise ValueError('Exact refit weight identities required')
    use=value['refit_loss']<=value['parent_loss']
    if (value['decision']!=('USE_REFIT'if use else'KEEP_TRAIN') or value['reason']!=('SOURCE_LOSS_NOT_INCREASED_USE_REFIT'if use else'SOURCE_LOSS_INCREASED_KEEP_TRAIN')
        or value['selected_model_sha256']!=value['refit_candidate_sha256'if use else'TRAIN_parent_sha256']):
        raise ValueError('Refit decision must retain the empirical non-worse program')
    identity=value['source_identity']
    if type(identity)is not dict or identity.get('role')!='TRAIN_FULL' or type(identity.get('rows'))is not int or identity['rows']<1:
        raise ValueError('Full eligible SOURCE identity required')

def validate_report(report):
    """New receipts must not turn a discarded full refit into a TRAIN_FULL model."""
    events=report.get('events',());comparisons=[e for e in events if e['event']=='REFIT_COMPARISON']
    if len(comparisons)>1:raise ValueError('One final full-refit comparison required')
    if comparisons and not recorded(report):raise ValueError('Refit comparison requires its explicit experimental policy')
    if report.get('status')!='COMPLETED':return
    refits=[e for e in events if e['event']=='NATIVE_FIT_STARTED'and e['phase']=='REFIT_FULL']
    if recorded(report)and refits and not comparisons:raise ValueError('Completed guarded refit requires a recorded comparison')
    if comparisons:
        e=comparisons[0];validate(e);final=events[-1]
        if final['event']!='FINAL_MODEL'or final['refit_full']!=(e['decision']=='USE_REFIT'):
            raise ValueError('Selected model role must match the guarded refit decision')
        eligible=final.get('eligible_refit_rows',final['input_rows'])
        expected=eligible if e['decision']=='USE_REFIT'else final['selection_TRAIN_rows']
        if final['final_fit_source_rows']!=expected or e['source_identity']['rows']!=eligible:
            raise ValueError('Guarded refit roster does not match finalization')

def validate_selected_weights(report,model):
    """Bind a final or preserved-TRAIN snapshot to its recorded weight state.

    A retained TRAIN anchor is a separate,explicitly partial state. Variant
    bundles validate their named selected packet separately;their primary
    view may legitimately be pure or tuned.
    """
    if report.get('status')=='PRESERVED_VERIFIED_TRAIN_ANCHOR_NOT_FINAL_REFIT':
        from .scalable import digest
        anchor=report.get('last_verified_anchor')
        if type(anchor)is not dict or digest(model)!=anchor.get('model_sha256'):
            raise ValueError('Partial snapshot weights must match the preserved TRAIN anchor')
        return
    if report.get('status')!='COMPLETED':return
    decision=next((e for e in report.get('events',())if e['event']=='REFIT_COMPARISON'),None)
    if decision is not None:
        from .scalable import digest
        if digest(model)!=decision['selected_model_sha256']:
            raise ValueError('Saved selected weights must match the guarded refit decision')
