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



def _sparse_binary_refit_risks(parent,candidate,table,labels,resources):
    """Optional exact inference shortcut, never a statistical refit decision."""
    from array import array
    from copy import copy
    from types import SimpleNamespace
    from .booster import BinaryHistogramBooster
    from .data import Binner
    from .scalable import Family,_managed_memory_pressure,risk
    from .scalable_backend import ScalableBackend
    from .scalable_data import Encoder,Resources,Table
    from .tree import HistogramTree

    # Do not bypass overridden operations, arbitrary callbacks, or live pressure
    # observation. Those contracts retain the original per-model call sequence.
    if (type(resources) is not Resources or resources.external is not None
        or (resources.pressure_reader is not None and resources.pressure_reader is not _managed_memory_pressure)
        or type(table) is not Table or type(labels) is not array or labels.typecode not in ('I','Q')
        or type(parent) is not Family or type(candidate) is not Family
        or type(parent.encoder) is not Encoder or type(candidate.encoder) is not Encoder
        or not len(table) or len(labels)!=len(table) or len(table)>16384
        or parent.task!='binary' or candidate.task!='binary' or parent.family!='boost' or candidate.family!='boost'
        or len(parent.models)!=1 or len(candidate.models)!=1 or parent.encoder.state()!=candidate.encoder.state()
        or len(parent.encoder.columns)!=table.width or any(c['kind']!='numeric' for c in parent.encoder.columns)
        or any(kind!='numeric' for kind in table.kinds)):
        return None
    models=(parent.models[0],candidate.models[0])
    def ordinary_numeric_backend(backend):
        return type(backend) is ScalableBackend and type(backend.nominal_sizes) is dict and not backend.nominal_sizes
    if any(type(model) is not BinaryHistogramBooster or not ordinary_numeric_backend(model.backend)
           or type(model.binner) is not Binner or model.n_classes is not None or model.objective!='binary_logloss'
           or model.n_features_!=table.width or len(model.binner.thresholds)!=table.width
           or not model.trees or len(model.trees)!=len(model.steps)
           or any(type(tree) is not HistogramTree or not ordinary_numeric_backend(tree.backend)
                  or any(not node.is_leaf and (type(node.feature) is not int or not 0<=node.feature<table.width)
                         for node in tree.nodes) for tree in model.trees) for model in models):
        return None
    # The existing Family scorer must admit the complete SOURCE as one block.
    # Retain its normal memory gate and never trade a larger prediction workspace for reuse.
    output_bytes=len(table)*40+64
    row_bytes=table.width*32+40+256
    workspace_bytes=output_bytes+len(table)*row_bytes*4
    if workspace_bytes>resources.bytes_limit:
        return None
    def column_keys(model):
        used=sorted({node.feature for tree in model.trees for node in tree.nodes if not node.is_leaf})
        return {j:(j,model.binner.max_bins,tuple(model.binner.thresholds[j])) for j in used}
    first,second=(column_keys(model) for model in models)
    shared=set(first.values())&set(second.values())
    # Enable this measured sparse-work path only if it avoids at least half the
    # ordinary two-model column scans. All other shapes keep the existing scorer.
    if len(first)+len(second)-len(shared)>table.width:
        return None
    resources.reserve(len(labels)*8,'Family loss workspace')
    resources.reserve(workspace_bytes,'Sparse binary refit comparison workspace')
    resources.check()
    encoded=parent.encoder.transform(table)
    cache={}
    class ProjectedColumns:
        _compact_columns=True
        def __init__(self,features):self.features=features
        def column(self,j):return encoded.column(self.features[j])
    def evaluate(model,keys,retain):
        resources.check()
        missing=[j for j,key in keys.items() if key not in cache]
        binner=SimpleNamespace(max_bins=model.binner.max_bins,thresholds=[model.binner.thresholds[j] for j in missing])
        values=ScalableBackend().bin(binner,ProjectedColumns(missing)) if missing else []
        bins=[None]*len(model.binner.thresholds)
        for j,key in keys.items():
            if key in cache:bins[j]=cache.pop(key)
        for j,column in zip(missing,values,strict=True):
            bins[j]=column
            if retain and keys[j] in shared:cache[keys[j]]=column
        # Traversal reads only validated split features. Column zero also gives
        # the row count, even when never used by a tree.
        if bins[0] is None:bins[0]=range(len(encoded))
        class BoundBins(ScalableBackend):
            def bin(self,actual_binner,actual_encoded):
                if actual_binner is not model.binner or actual_encoded is not encoded:
                    raise ValueError('Sparse refit bin scope changed')
                return bins
        local=copy(model)
        local.backend=BoundBins()
        probabilities=[math.fsum((value,))/1 for value in local.predict_proba(encoded)]
        resources.check()
        return risk('binary',labels,probabilities)
    return evaluate(models[0],first,True),evaluate(models[1],second,False)

def choose(parent,candidate,table,labels,resources):
    """No training, no SEARCH selection, and no unknown future labels."""
    from .scalable import _family_risk,digest,data_identity
    started=perf_counter()
    if (parent.task,parent.family,parent.genome,parent.params)!=(candidate.task,candidate.family,candidate.genome,candidate.params):
        raise ValueError('Refit comparison requires the same frozen learner and numerical parameters')
    if (parent.encoder.names!=candidate.encoder.names or
        [c['kind']for c in parent.encoder.columns]!=[c['kind']for c in candidate.encoder.columns]):
        raise ValueError('Refit comparison requires compatible feature schemas')
    # Keep one prediction block at a time and preserve exact averaging.
    pair = _sparse_binary_refit_risks(parent,candidate,table,labels,resources)
    if pair is None:
        parent_loss = _family_risk(parent, table, labels, resources)
        candidate_loss = _family_risk(candidate, table, labels, resources)
    else:
        parent_loss,candidate_loss=pair
    use_refit=candidate_loss<=parent_loss
    selected=candidate if use_refit else parent
    parent_sha256=digest(parent.packet())
    candidate_sha256=digest(candidate.packet())
    evidence=dict(policy=POLICY,decision='USE_REFIT'if use_refit else'KEEP_TRAIN',
        reason='SOURCE_LOSS_NOT_INCREASED_USE_REFIT'if use_refit else'SOURCE_LOSS_INCREASED_KEEP_TRAIN',
        TRAIN_parent_sha256=parent_sha256,refit_candidate_sha256=candidate_sha256,
        selected_model_sha256=candidate_sha256 if use_refit else parent_sha256,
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
    events=report.get('events',())
    comparisons=[i for i,event in enumerate(events) if event['event']=='REFIT_COMPARISON']
    if len(comparisons)>1:raise ValueError('One final full-refit comparison required')
    enabled=recorded(report)
    if comparisons and not enabled:raise ValueError('Refit comparison requires its explicit experimental policy')
    if report.get('status')!='COMPLETED':return
    refits=[i for i,event in enumerate(events) if event['event'] in
            ('NATIVE_FIT_STARTED','NATIVE_FIT_COMPLETED','CACHE_HIT') and event['phase']=='REFIT_FULL']
    if enabled and refits and not comparisons:
        raise ValueError('Completed guarded refit requires a recorded comparison')
    if comparisons:
        comparison=comparisons[0]
        if not any(events[i]['event'] in ('NATIVE_FIT_COMPLETED','CACHE_HIT') for i in refits):
            raise ValueError('Refit comparison requires a completed or reused full-refit acquisition')
        if comparison<=refits[-1]:
            raise ValueError('Refit comparison must follow the completed refit acquisition')
        e=events[comparison];validate(e);final=events[-1]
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
    events=report.get('events',())
    proof=any(e['event']=='MUTATION_EQUIVALENCE' for e in events)
    if proof or (events and 'fitted_model_sha256' in events[-1]):
        from .scalable import digest
        if not events or events[-1].get('fitted_model_sha256')!=digest(model):
            raise ValueError('Proved mutation final state must match its recorded weights')
    decision=next((e for e in events if e['event']=='REFIT_COMPARISON'),None)
    if decision is not None:
        from .scalable import digest
        if digest(model)!=decision['selected_model_sha256']:
            raise ValueError('Saved selected weights must match the guarded refit decision')
