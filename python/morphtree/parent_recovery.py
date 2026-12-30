"""Retain a completed, scored native parent without retrying a failed stage."""
from dataclasses import asdict
import math,time

STATUS='VALID_PARENT_RETAINED'
FIELDS={'schema','selected_model_sha256','source_role','error_type','failed_stage','refit_requested','refit_completed','discarded_component_keys','no_retry','training_complete','parent_training_complete'}

def retain(estimator,error,start):
    """Finalize only within the producer-reserved terminal headroom."""
    from .scalable_receipts import RECOVERY_EVENT_HEADROOM
    if getattr(estimator,'_receipt_finalization',False):raise RuntimeError('Nested receipt finalization is invalid')
    estimator._ledger.ensure_capacity(RECOVERY_EVENT_HEADROOM,owner=getattr(estimator,'_res',None),finalizing=True)
    estimator._receipt_finalization=True
    try:return _retain(estimator,error,start)
    finally:estimator.__dict__.pop('_receipt_finalization',None)


def _retain(estimator,error,start):
    from .scalable import digest
    family=estimator._attempt_valid_parent
    if family is None:raise RuntimeError('A verified parent is required before recovery')
    if getattr(estimator,'_research_initial_parent',None)is None:
        estimator._research_initial_parent=family
    shape=estimator._attempt_shape;classes=estimator._attempt_classes;risk=estimator._attempt_valid_risk
    if type(risk) not in (int,float) or not math.isfinite(risk):raise ValueError('A finite recorded parent risk is required')
    report=estimator.last_attempt_;events=report['events'];params=asdict(family.params)
    if not any(e['event']=='SCREEN_COMPLETED' for e in events):
        estimator._event('SCREEN_COMPLETED',losses=dict(report['screening_evaluated_losses']),parent=family.family,seconds=time.perf_counter()-start)
        estimator._event('INITIAL_PROGRAM',family=family.family,program=family.genome.to_dict(),parameters=params)
    frozen=[e for e in events if e['event']=='PROGRAM_FROZEN']
    if frozen and frozen[-1]['genome_sha256']!=digest(family.genome.to_dict()):raise ValueError('Retained parent must match the frozen structure')
    if not frozen:estimator._event('PROGRAM_FROZEN',genome_sha256=digest(family.genome.to_dict()))
    baseline=next((e for e in events if e['event']=='NUMERIC_BASELINE'),None)
    if baseline is None:
        estimator._event('NUMERIC_BASELINE',program=family.genome.to_dict(),parameters=params,SEARCH=risk,enabled=estimator.use_optuna)
        baseline=events[-1]
    previous_selection=next((e for e in reversed(events) if e['event']=='NUMERIC_SELECTION'),None)
    estimator._event('NUMERIC_SELECTION',baseline_parameters=baseline['parameters'],retained_parameters=params,baseline_SEARCH=baseline['SEARCH'],retained_SEARCH=risk,reason='LOCAL_RESOURCE_STOP_RETAINED_VERIFIED_PARENT')
    starts=[e for e in events if e['event']=='NATIVE_FIT_STARTED'];ends={e['component_key'] for e in events if e['event']=='NATIVE_FIT_COMPLETED'}
    discarded=[e['component_key'] for e in starts if e['component_key'] not in ends]
    last_phase = starts[-1]['phase'] if starts else None
    # Input and receipt reservations can fail before REFIT_FULL emits a fit start.
    entered_refit = (estimator.refit_full and previous_selection is not None
                     and getattr(estimator, '_research_selected_before_refit', None) is not None)
    if last_phase == 'REFIT_FULL' or entered_refit:
        phase = 'REFIT'
    elif any(e['event'] == 'OPTUNA_ASK' for e in events):
        phase = 'NUMERIC'
    elif last_phase in ('OOF', 'DESCENDANT') or any(e['event'] in ('DIAGNOSIS', 'OOF_FOLD') for e in events):
        # A first OOF reservation already establishes the attempted stage,
        # even if no fold or diagnostic result was completed.
        phase = 'EVOLUTION'
    else:
        phase = 'SCREEN_OR_EVOLUTION_ENTRY'
    packet=family.packet();identity=digest(packet)
    report['retained_parent']=dict(schema='NATIVE_RETAINED_PARENT_220_1',selected_model_sha256=identity,source_role='TRAIN',error_type=type(error).__name__,failed_stage=phase,refit_requested=estimator.refit_full,refit_completed=False,discarded_component_keys=discarded,no_retry=True,training_complete=False,parent_training_complete=True)
    report['previous_numeric_decision_before_stop']=previous_selection
    report['last_verified_anchor']=dict(model_sha256=identity,SEARCH=risk,source_role='TRAIN',final_refit=False)
    report['status']=STATUS;report['structural_stop_reason']='LOCAL_RESOURCE_STOP_PARENT_RETAINED'
    res=estimator._res
    report['resource_usage']=dict(baseline_RSS_bytes=res.base_rss,sampled_peak_RSS_bytes=res.peak_rss,baseline_private_commit_bytes=res.base_commit,sampled_peak_private_commit_bytes=res.peak_commit)
    report['seconds']=time.perf_counter()-start
    wanted={e['parent_sha256'] for e in events if e['event']=='DIAGNOSIS'};all_evidence=getattr(estimator,'diagnostic_profiles_',{})
    estimator._interrupted_evidence=all_evidence;estimator.diagnostic_profiles_={k:v for k,v in all_evidence.items() if k in wanted}
    estimator._event('FIT_STOPPED',error_type=type(error).__name__)
    estimator.model_=family;estimator.classes_=classes;estimator.task_=family.task;estimator.best_family_=family.family;estimator.best_params_=params;estimator.n_features_in_=shape['features']
    estimator._event('FINAL_MODEL',input_rows=shape['rows'],selection_TRAIN_rows=shape['train'],SEARCH_rows=shape['search'],final_fit_source_rows=shape['train'],refit_full=False,SEARCH_primary_before_refit=risk,selection_metric_is_independent=False,nominal_columns=sum(c['kind']=='categorical' for c in family.encoder.columns),source_storage_bytes=shape['storage'],all_rows_accounted=True,**shape.get('final_row_scope', {}))
    from .scalable_receipts import verify,validate_recorded_selection
    report['receipt_verification']=verify(report['events'])
    report['selection_verification']=validate_recorded_selection(report);estimator.report_=report
    # Old phase-weight views have an incomplete procedure history. Persist only
    # the verified selected parent under schema4, never a schema3 variants bundle
    # that would mislabel interrupted training as a completed original fit.
    report['phase_variants_after_stop']='SELECTED_PARENT_ONLY; interrupted phase receipts preserved, no synthetic completed variants'
    for key in ('checkpoint_path_','_retained_variants','_variant_selection','_interrupted_anchor','_research_structural_before_numeric','_research_selected_before_refit'):estimator.__dict__.pop(key,None)
    estimator._attempt_anchor=dict(model=packet,classes=classes,SEARCH=risk,source_role='TRAIN',final_refit=False)
    estimator.__dict__.pop('_res',None)
    return estimator

def validate(report,packet):
    from .scalable import digest
    if report.get('status')!=STATUS:raise ValueError('Retained-parent schema requires its exact status')
    meta=report.get('retained_parent')
    if type(meta)is not dict or set(meta)!=FIELDS or meta['schema']!='NATIVE_RETAINED_PARENT_220_1':raise ValueError('Exact retained-parent evidence required')
    if meta['selected_model_sha256']!=digest(packet) or report.get('last_verified_anchor',{}).get('model_sha256')!=digest(packet):raise ValueError('Retained parent identity mismatch')
    if meta['source_role']!='TRAIN' or meta['training_complete'] is not False or meta['parent_training_complete'] is not True or meta['refit_completed'] is not False or meta['no_retry'] is not True or type(meta['refit_requested'])is not bool:raise ValueError('Completed TRAIN parent, not a complete requested procedure, required')
    if meta['error_type'] not in ('OperationDeadlineExceeded','OperationReservationExceeded'):raise ValueError('Only typed local resource stops are recoverable')
    events=report['events'];starts=[e for e in events if e['event']=='NATIVE_FIT_STARTED'];ends=[e for e in events if e['event']=='NATIVE_FIT_COMPLETED'];mapping={e['component_key']:e for e in starts}
    if len(mapping)!=len(starts) or len({e['component_key'] for e in ends})!=len(ends):raise ValueError('Unique component custody required')
    for e in ends:
        if e['component_key'] not in mapping or mapping[e['component_key']]['ordinal']!=e['ordinal'] or mapping[e['component_key']]['reserved_scalar_trees']!=e['actual_scalar_trees']:raise ValueError('Invalid completed component')
    missing=[e['component_key'] for e in starts if e['component_key'] not in {v['component_key'] for v in ends}]
    if missing!=meta['discarded_component_keys']:raise ValueError('Uncompleted components must be declared discarded')
    if events[-1]['event']!='FINAL_MODEL' or events[-1]['refit_full'] or events[-1]['final_fit_source_rows']!=events[-1]['selection_TRAIN_rows']:raise ValueError('TRAIN parent finalization required')
    if not any(e['event']=='PROGRAM_FROZEN' and e['genome_sha256']==digest(packet['genome']) for e in events):raise ValueError('Retained program freeze required')
    return True
