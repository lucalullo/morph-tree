"""Compact operation custody, not an authentication or scientific-usefulness claim.

Dataset buffers stay outside JSON. Digests bind typed source columns, schema,
ordered views and actual labels. Call-local completed-model caches never admit
foreign persisted results; chain verification does not authorize budget replay.
"""
import hashlib
import json
import math
import sys
import uuid

MAX_OPERATION_BYTES=1024*1024
MAX_OPERATION_EVENTS=10000
# Recovery emits at most seven events,including a missing screen/origin.
# Keep one additional slot so ordinary emission cannot consume its terminal chain.
RECOVERY_EVENT_HEADROOM=8
ENVELOPE={'receipt_schema','call_id','sequence','previous','sha256'}
FIELDS={
 'INITIAL_PROGRAM':{'family','program','parameters'},
 'MUTATION_NO_OP':{'generation','parent_program','proposal','reason'},
 'MUTATION_EVIDENCE':{'generation','parent_program','child_program','changed_genes','parent_parameters','child_parameters','TRAIN_identity','SEARCH_identity','seed','parent_model_sha256','child_model_sha256','decision'},
 'MUTATION_AUDIT':{'generation','operator','classification','reason','changed_genes','numeric_changes','parent_program','child_program','parent_model_sha256','child_model_sha256','comparison','decision'},
 'NUMERIC_BASELINE':{'program','parameters','SEARCH','enabled'},
 'NUMERIC_SELECTION':{'baseline_parameters','retained_parameters','baseline_SEARCH','retained_SEARCH','reason'},
 'CALL_STARTED':{'engine_sha256','scope','requested_task'},
 'RESOURCE_PLAN':{'plan'},
 'AUTOMATIC_FINALIZATION_TIME':{'domain_recomputed','elapsed_seconds','full_to_train_row_ratio','maximum_estimators','measured_seconds_per_scalar_tree','observations','overhead_reserve_seconds','program_sha256','refit','remaining_trials','safety_factor','scalar_classes','scope','seconds'},
 'INPUT_PREPARED':{'rows','features','seconds','storage_bytes','input_identity'},
 'NATIVE_FIT_STARTED':{'ordinal','phase','rows','source_rows','family','cache_key','component_key','effective_rows_sha256','effective_labels_sha256','seed','params_sha256','preprocessing_sha256','program_sha256','role','reserved_scalar_trees'},
 'NATIVE_FIT_COMPLETED':{'ordinal','phase','seconds','component_key','actual_scalar_trees'},
 'CACHE_HIT':{'phase','family','rows','cache_key'},
 'SCREEN_COMPLETED':{'losses','parent','seconds'},
 'OOF_FOLD':{'parent_sha256','program_sha256','fit_rows','held_rows','disjoint','encoder_sha256','fit_indices_sha256','held_indices_sha256'},
 'DIAGNOSIS_SKIPPED':{'generation','parent_sha256','reason','OOF_fits','inactive_operator_proofs'},
 'DIAGNOSIS_NOT_REQUESTED':{'generation','parent_sha256','reason','OOF_fits','active_operator_count'},
 'DIAGNOSIS':{'parent_sha256','task','OOF_primary','fold_rows','TRAIN_only','fold_encoder_local','features_examined','region_count','profile_sha256','causal_status','seconds'},
 'MUTATION':{'generation','parent_sha256','child_sha256','child_program','parent_SEARCH','child_SEARCH','decision','seconds'},
 'PROGRAM_FROZEN':{'genome_sha256'},
 'PIPELINE_PREVIEW':{'step','evidence'},
 'OPTUNA_ASK':{'number','genome_sha256'},
 'OPTUNA_COMPLETE':{'number','SEARCH','parameters'},
 'REFIT_POLICY':{'policy','enabled','experimental'},
 'REFIT_COMPARISON':{'policy','decision','reason','TRAIN_parent_sha256','refit_candidate_sha256','selected_model_sha256','source_identity','parent_loss','refit_loss','metric','seconds'},
 'BIN_PREPARATION_CACHE':{'limit_bytes','retained_bytes','entries','hits','misses','bypassed','evictions','peak_retained_bytes','reused_rows','preparation_seconds','integrity_seconds'},
 'FINAL_MODEL':{'input_rows','selection_TRAIN_rows','SEARCH_rows','final_fit_source_rows','refit_full','SEARCH_primary_before_refit','selection_metric_is_independent','nominal_columns','source_storage_bytes','all_rows_accounted'},
 'FIT_STOPPED':{'error_type'},
 'TEMPORARY_PARENT_SELECTION':{'format','default','predictive_qualification','preregistration_sha256','minimum_relevant_difference','confidence','contrast_bound','independence_assumption','uncertainty_scope','comparisons','selected'},
 'TEMPORARY_PARENT_BRANCH_STARTED':{'family','branch','maximum_mutation_attempts'},
 'TEMPORARY_PARENT_BRANCH_COMPLETED':{'family','branch','model_sha256','SEARCH','stop_reason','introspection'},
 'SINGLE_FINAL_PARENT_SELECTED':{'family','model_sha256','SEARCH','branches','ensemble'},
}

MUTATION_AUDIT_EXTENSION={'executable_changes','inactive_changes','observed_child_program','requested_change'}


def valid_fields(event, keys):
    required=FIELDS.get(event)
    if event=='FINAL_MODEL' and {'reused_selected_model_sha256','reused_origins_sha256'} <= keys:
        keys=keys-{'reused_selected_model_sha256','reused_origins_sha256'}
    return required is not None and (keys==required or (
        event=='MUTATION_AUDIT' and keys==required|MUTATION_AUDIT_EXTENSION) or (
        event=='DIAGNOSIS' and keys==required|{'OOF_scope','whole_adaptive_procedure_OOF'}) or (
        event=='FINAL_MODEL' and keys==required|{'eligible_refit_rows','excluded_diagnostic_rows'}))


def validate_diagnostic_values(event,fields):
    if event=='AUTOMATIC_FINALIZATION_TIME':
        numeric=('seconds','elapsed_seconds','measured_seconds_per_scalar_tree','full_to_train_row_ratio','safety_factor','overhead_reserve_seconds')
        if any(type(fields[k]) not in (int,float) or not math.isfinite(fields[k]) for k in numeric):
            raise ValueError('Finite automatic finalization time metadata required')
        if (fields['elapsed_seconds']<0 or fields['seconds']<=fields['elapsed_seconds']
                or fields['measured_seconds_per_scalar_tree']<=0 or fields['full_to_train_row_ratio']<1
                or any(type(fields[k]) is not int or fields[k]<1 for k in ('observations','maximum_estimators','scalar_classes'))
                or type(fields['remaining_trials']) is not int or fields['remaining_trials']<0
                or type(fields['refit']) is not bool or fields['domain_recomputed'] is not False
                or fields['safety_factor']!=1.25 or fields['overhead_reserve_seconds']!=5.
                or type(fields['program_sha256']) is not str or len(fields['program_sha256'])!=64
                or any(c not in '0123456789abcdef' for c in fields['program_sha256'])
                or fields['scope']!='Observed training rate forecast; not a guaranteed deadline or external-budget extension'):
            raise ValueError('Invalid automatic finalization time metadata')
    if event=='PIPELINE_PREVIEW':
        step=fields['step'];body=fields['evidence']
        if step not in ('PROGRAM_FROZEN','NUMERIC_BASELINE','OPTUNA_ASK','OPTUNA_COMPLETE','NUMERIC_SELECTION','REFIT_COMPARISON') or type(body)is not dict or not valid_fields(step,set(body)):
            raise ValueError('Typed local completion steps required;not a global structural freeze')
        validate_diagnostic_values(step,body)
    if event=='FINAL_MODEL' and 'eligible_refit_rows'in fields:
        if (any(type(fields[k])is not int or fields[k]<0 for k in ('eligible_refit_rows','excluded_diagnostic_rows'))
                or fields['eligible_refit_rows']+fields['excluded_diagnostic_rows']!=fields['input_rows']):
            raise ValueError('Explicit eligible and excluded diagnostic refit rows required')
    if event=='REFIT_POLICY':
        from .refit_safety import POLICY
        if fields['policy']!=POLICY or type(fields['enabled'])is not bool or fields['experimental']is not True:raise ValueError('Explicit experimental refit policy required')
    if event=='REFIT_COMPARISON':
        from .refit_safety import validate
        validate(fields)
    if event=='DIAGNOSIS_NOT_REQUESTED':
        if (fields['reason'] not in ('FROZEN_BLIND_POLICY','TRAIN_TYPED_PROPOSAL_NO_OOF') or type(fields['OOF_fits']) is not int or fields['OOF_fits']!=0
                or type(fields['generation']) is not int or fields['generation']<0
                or type(fields['active_operator_count']) is not int or fields['active_operator_count']<1):
            raise ValueError('An explicit blind strategy skips diagnosis, not operator applicability')
    if event=='DIAGNOSIS' and 'OOF_scope' in fields:
        if (fields['OOF_scope']!='CONDITIONAL_ON_SELECTED_PROGRAM'
                or fields['whole_adaptive_procedure_OOF'] is not False):
            raise ValueError('Ordinary OOF scope must remain conditional on the chosen program')
    if event=='DIAGNOSIS_SKIPPED':
        proofs=fields['inactive_operator_proofs']
        if (fields['reason']!='ALL_REMAINING_OPERATORS_PROVED_INACTIVE'
                or type(fields['OOF_fits']) is not int or fields['OOF_fits']!=0
                or type(fields['generation']) is not int or fields['generation']<0
                or type(proofs) is not list or not proofs):
            raise ValueError('A skipped diagnosis requires zero OOF fits and inactive operator proofs')
        for proof in proofs:
            if (type(proof) is not dict or set(proof)!={'gene','program','active','inactive'}
                    or proof['active'] is not False or proof['gene']!='growth_policy'
                    or set(proof['inactive'])!={'growth_policy'}
                    or proof['inactive']['growth_policy'] not in
                        ('AT_MOST_ONE_SPLIT_NO_COMPETING_FRONTIER','ROOT_ONLY_NO_LOOKAHEAD_OR_COMPETING_FRONTIER')):
                raise ValueError('Only a demonstrated inactive native operator can skip diagnosis')


def canonical(v):
    raw=json.dumps(v,sort_keys=True,allow_nan=False,separators=(',',':')).encode('utf8')
    if len(raw)>MAX_OPERATION_BYTES:raise ValueError('Operation metadata exceeds finite allowance; data belong in buffers/artifacts')
    return raw


def sha(v):return hashlib.sha256(canonical(v)).hexdigest()
def framed(h,text):
    raw=text.encode('utf8');h.update(len(raw).to_bytes(8,'little'));h.update(raw)


def schema_digest(names,kinds,vocabularies):
    h=hashlib.sha256(b'SCALABLE_TYPED_SCHEMA_1')
    framed(h,'POSITIONAL' if names is None else 'NAMED')
    if names is not None:
        for name in names:framed(h,name)
    for kind,words in zip(kinds,vocabularies):
        framed(h,kind);h.update(len(words).to_bytes(8,'little'))
        for word in words:framed(h,word)
    return h.hexdigest()


def encoder_digest(encoder):return schema_digest(encoder.names,[c['kind'] for c in encoder.columns],[c.get('vocabulary',()) for c in encoder.columns])


def data_identity(table,labels,role):
    if role not in ('USER_INPUT','TRAIN','TRAIN_FULL','SEARCH'):raise ValueError('Explicit learning-source role')
    if len(labels)!=len(table):raise ValueError('Aligned source/labels for identity')
    h=hashlib.sha256(b'SCALABLE_ARRAY_SOURCE_1')
    schema=schema_digest(table.names,table.kinds,table.vocab);framed(h,schema);framed(h,sys.byteorder)
    for c in table.columns:
        framed(h,c.typecode);h.update(len(c).to_bytes(8,'little'));h.update(memoryview(c))
    source=h.hexdigest()
    selected=hashlib.sha256(memoryview(table.indices)).hexdigest() if table.indices is not None else sha({'range_start':0,'range_stop':len(table)})
    return dict(schema='SCALABLE_DATA_ID_1',source_sha256=source,schema_sha256=schema,effective_indices_sha256=selected,labels_sha256=hashlib.sha256(memoryview(labels)).hexdigest(),rows=len(table),features=table.width,role=role,byteorder=sys.byteorder,label_typecode=labels.typecode)


class Ledger:
    def __init__(self):self.call_id=uuid.uuid4().hex;self.previous='0'*64;self.sequence=0
    def ensure_capacity(self,count,*,owner=None,finalizing=False):
        """Admit metadata before work,retaining bounded recovery headroom."""
        if type(count)is not int or count<0 or type(finalizing)is not bool:raise ValueError("Typed nonnegative receipt reservation required")
        reserve=0 if finalizing else RECOVERY_EVENT_HEADROOM
        if self.sequence+count+reserve>MAX_OPERATION_EVENTS:
            from .operation_limits import OperationReservationExceeded
            raise OperationReservationExceeded(f"Operation receipt allowance {MAX_OPERATION_EVENTS} events; requested {count}, used {self.sequence}, recovery reserve {reserve}",owner=owner)
    def emit(self,event,fields):
        self.ensure_capacity(1,finalizing=True)
        if not valid_fields(event,set(fields)):raise ValueError('Exact operation metadata schema: '+event)
        validate_diagnostic_values(event,fields)
        v=dict(event=event,**fields,receipt_schema='SCALABLE_OPERATION_1',call_id=self.call_id,sequence=self.sequence,previous=self.previous);v['sha256']=sha(v)
        self.previous=v['sha256'];self.sequence+=1;return v


def verify(events):
    if type(events) is not list or not events or len(events)>MAX_OPERATION_EVENTS:raise ValueError('Bounded nonempty receipt chain')
    previous='0'*64;call_id=None
    for i,event in enumerate(events):
        if (type(event) is not dict or not ENVELOPE.issubset(event)
                or not valid_fields(event.get('event'),set(event)-ENVELOPE-{'event'})):raise ValueError('Invalid receipt fields')
        validate_diagnostic_values(event['event'],event)
        if event['receipt_schema']!='SCALABLE_OPERATION_1' or type(event['sequence']) is not int or event['sequence']!=i or event['previous']!=previous:raise ValueError('Broken receipt order')
        if type(event['call_id']) is not str or len(event['call_id'])!=32 or any(c not in '0123456789abcdef' for c in event['call_id']):raise ValueError('Malformed call identity')
        if call_id is None:call_id=event['call_id']
        if event['call_id']!=call_id:raise ValueError('Cross-call receipt replay')
        body={k:v for k,v in event.items() if k!='sha256'}
        if event['sha256']!=sha(body):raise ValueError('Changed operation receipt')
        previous=event['sha256']
    if events[0]['event']!='CALL_STARTED':raise ValueError('Missing call identity origin')
    return dict(status='VERIFIED_HASH_CHAIN',events=len(events),call_id=call_id,final_sha256=previous,completion='FINAL_MODEL' if events[-1]['event']=='FINAL_MODEL' else 'PARTIAL_OR_NONTRAINING_CHAIN',authority='Integrity/custody only, not authorization or independent scientific validity')

def validate_frozen_program(report,genome):
    """Modern completed snapshots bind weights' learner to the actual freeze.

    A valid hash chain alone cannot establish this semantic relationship.
    Legacy/partial model scopes keep their explicitly weaker contracts.
    """
    if report.get('status')!='COMPLETED':return
    events=report['events'];frozen=[e for e in events if e['event']=='PROGRAM_FROZEN']
    identity=sha(genome)
    if len(frozen)!=1 or frozen[0]['genome_sha256']!=identity:
        raise ValueError('Completed model program must match its single recorded structural freeze')
    for event in events:
        if event['event']=='OPTUNA_ASK'and(event['sequence']<=frozen[0]['sequence']or event['genome_sha256']!=identity):
            raise ValueError('Numerical trials require the matching preceding program freeze')
        if event['event']=='NATIVE_FIT_STARTED'and event['phase']in('NUMERIC','REFIT_FULL')and(event['sequence']<=frozen[0]['sequence']or event['program_sha256']!=identity):
            raise ValueError('Numerical/refit components must execute the frozen program')

def validate_selected_parameters(report,model):
    """Bind final learner parameters to the recorded numerical choice.

    Apply to the named selected model,not an active pure/tuned view. Partial
    TRAIN anchors and historical reports without this event keep their own
    evidence scope;no unrecorded numerical decision is inferred.
    """
    if report.get('status')!='COMPLETED':return
    selections=[e for e in report.get('events',())if e['event']=='NUMERIC_SELECTION']
    if selections and(len(selections)!=1 or model.get('params')!=selections[0]['retained_parameters']):
        raise ValueError('Selected model parameters must match the recorded numerical selection')
    if report.get('native_fits')==0:
        events=report.get('events',[])
        if not events or events[-1]['event']!='FINAL_MODEL':raise ValueError('Reused selected weights require a final receipt')
        selected=events[-1].get('reused_selected_model_sha256')
        if selected is None:
            # Historical chains before the final weight digest was emitted:
            # only a retained structural edge with no subsequent new weights
            # determines the selected packet unambiguously.
            edges=[e for e in events if e['event']=='MUTATION']
            if (not edges or events[-1]['refit_full'] or any(e['event'] in
                    ('OPTUNA_COMPLETE','TEMPORARY_PARENT_BRANCH_STARTED') for e in events)):
                raise ValueError('Selected reused weights lack an unambiguous historical identity')
            edge=edges[-1];selected=edge['child_sha256'] if edge['decision']=='ACCEPT' else edge['parent_sha256']
        from .scalable import digest
        if digest(model)!=selected:raise ValueError('Selected reused weights differ from the recorded final choice')

def _validate_event_order(events, completed):
    """Check the serial component lifecycle and one decision per branch attempt."""
    branch = None
    branches = set()
    attempts = {}
    next_ordinal = 1
    active_component = None
    for event in events:
        kind = event['event']
        if kind == 'NATIVE_FIT_STARTED':
            ordinal = event['ordinal']
            if active_component is not None or type(ordinal) is not int or ordinal != next_ordinal:
                raise ValueError('A native component must start once in physical order')
            active_component = (ordinal, event['phase'], event['component_key'], event['reserved_scalar_trees'])
            next_ordinal += 1
        elif kind == 'NATIVE_FIT_COMPLETED':
            identity = (event['ordinal'], event['phase'], event['component_key'], event['actual_scalar_trees'])
            if type(event['ordinal']) is not int or active_component != identity:
                raise ValueError('A native component must complete its matching open reservation once')
            active_component = None
        elif kind == 'TEMPORARY_PARENT_BRANCH_STARTED':
            identity = (event['family'], event['branch'])
            if branch is not None or identity in branches:
                raise ValueError('A temporary parent branch must start once')
            branches.add(identity)
            branch = identity
        elif kind == 'TEMPORARY_PARENT_BRANCH_COMPLETED':
            if branch != (event['family'], event['branch']):
                raise ValueError('A temporary parent branch must complete its matching start')
            branch = None
        elif kind in ('MUTATION_AUDIT', 'MUTATION'):
            generation = event['generation']
            if type(generation) is not int or generation < 0:
                raise ValueError('A mutation attempt requires a nonnegative generation')
            if kind == 'MUTATION_AUDIT':
                edge = (event['parent_model_sha256'], event['child_model_sha256'], event['decision'])
            else:
                edge = (event['parent_sha256'], event['child_sha256'], event['decision'])
            previous = attempts.get(branch)
            if previous is not None and generation <= previous[0]:
                matching_transition = (kind == 'MUTATION' and event['decision'] in ('ACCEPT', 'ROLLBACK')
                                       and previous == (generation, 'MUTATION_AUDIT', edge))
                if not matching_transition:
                    raise ValueError('Duplicate or out-of-order mutation decision in this branch')
            attempts[branch] = (generation, kind, edge)
    if completed and (active_component is not None or branch is not None):
        raise ValueError('Completed fit has an open component or temporary parent branch')


def paired_training_contexts(left, right, *, task, family, parent_program, child_program, parameters, engine_sha256):
    """Verify a common training design and each program's own acquisition."""
    if type(left) is not dict or type(right) is not dict or left.keys() != right.keys():
        return False
    if 'shared_acquisition' not in left:
        return left == right
    if not {'TRAIN', 'seed', 'preprocessing_sha256', 'component_scope_sha256'} <= left.keys():
        return False
    if any(left[k] != right[k] for k in left if k != 'shared_acquisition'):
        return False
    native_provider = None
    for context, program in ((left, parent_program), (right, child_program)):
        receipt = context['shared_acquisition']
        if type(receipt) is not dict or set(receipt) != {'schema', 'provider', 'acquisition_sha256'}:
            return False
        provider = receipt['provider']
        if type(provider) is not dict:
            return False
        if provider != {'implementation': 'python'}:
            if set(provider) != {'implementation', 'binary_sha256'} or provider['implementation'] not in ('native_full', 'native_histogram'):
                return False
            binary = provider['binary_sha256']
            if type(binary) is not str or len(binary) != 64 or any(c not in '0123456789abcdef' for c in binary):
                return False
            # A typed child may deliberately run on Python. When both sides
            # use a native provider they must belong to the same bound session.
            if native_provider is not None and native_provider != provider:
                return False
            native_provider = provider
        expected = sha(dict(data=context['TRAIN'], preprocessing_sha256=context['preprocessing_sha256'],
                            task=task, family=family, genome=program, params=parameters,
                            seed=context['seed'], engine_sha256=engine_sha256))
        if receipt['schema'] != 'SHARED_ACQUISITION_BACKEND_1' or receipt['acquisition_sha256'] != expected:
            return False
    return True


def completed_origin(model, events, engine_sha256):
    """Retain the original ordered native starts/completions for a shared family."""
    from dataclasses import asdict
    from .scalable import digest
    context=model._comparison_context
    return dict(engine_sha256=engine_sha256, provider=context['shared_acquisition']['provider'],
                TRAIN=context['TRAIN'],preprocessing_sha256=context['preprocessing_sha256'],seed=context['seed'],
                task=model.task,family=model.family,program=model.genome.to_dict(),parameters=asdict(model.params),
                model_sha256=digest(model.packet()),events=events)


def validate_reused_families(report, packet):
    """Prove every hit of a zero-physical-fit snapshot from original component receipts."""
    from .scalable import digest
    events=report['events']
    hits=[e for e in events if e['event']=='CACHE_HIT']
    proofs=report.get('completed_acquisition_origins')
    if (not hits or type(proofs) is not dict or report.get('cache_hits')!=len(hits)
            or set(proofs)!={e['cache_key'] for e in hits}):
        raise ValueError('Every reused family needs its original physical work')
    if 'reused_origins_sha256' in events[-1] and digest(proofs)!=events[-1]['reused_origins_sha256']:
        raise ValueError('Completed acquisition origins differ from the finalization receipt')
    models={}
    for key,proof in proofs.items():
        if type(proof) is not dict or set(proof)!={'engine_sha256','provider','TRAIN','preprocessing_sha256','seed','task','family','program','parameters','model_sha256','events'}:
            raise ValueError('Original native family work required')
        p=proof['parameters'];family=proof['family'];seed=proof['seed'];work=proof['events']
        if (family not in ('boost','bag') or type(p) is not dict or type(work) is not list or not work
                or type(proof['model_sha256']) is not str or len(proof['model_sha256'])!=64
                or any(c not in '0123456789abcdef' for c in proof['model_sha256'])):
            raise ValueError('Missing physical family components')
        expected=1 if family=='boost' else p['n_estimators']
        if len(work)!=2*expected:raise ValueError('Incomplete original family training')
        base=dict(data=proof['TRAIN'],preprocessing_sha256=proof['preprocessing_sha256'],task=proof['task'],
                  family=family,genome=proof['program'],params=p,seed=seed)
        origin_key=sha(dict(base,engine_sha256=proof['engine_sha256']))
        if key!=sha(dict(base,engine_sha256=events[0]['engine_sha256'])):
            raise ValueError('Shared family does not match this producing call')
        provider=proof['provider']
        if provider!={'implementation':'python'} and (type(provider) is not dict or set(provider)!={'implementation','binary_sha256'}
                or provider.get('implementation') not in ('native_histogram','native_full') or type(provider['binary_sha256']) is not str
                or len(provider['binary_sha256'])!=64 or any(c not in '0123456789abcdef' for c in provider['binary_sha256'])):
            raise ValueError('Invalid original family backend')
        previous=work[0]['previous'];sequence=work[0]['sequence'];origin_call=work[0]['call_id']
        for offset,entry in enumerate(work):
            if (entry['previous']!=previous or entry['sequence']!=sequence+offset or entry['call_id']!=origin_call
                    or not valid_fields(entry['event'],set(entry)-ENVELOPE-{'event'})
                    or entry['sha256']!=sha({k:v for k,v in entry.items() if k!='sha256'})):
                raise ValueError('Broken physical acquisition receipt')
            previous=entry['sha256']
        for i,(start,end) in enumerate(zip(work[::2],work[1::2])):
            actual=p if family=='boost' else dict(p,n_estimators=1,learning_rate=1.)
            if (start['event']!='NATIVE_FIT_STARTED' or end['event']!='NATIVE_FIT_COMPLETED'
                    or start['cache_key']!=origin_key or start['family']!=family or start['seed']!=seed+i
                    or start['program_sha256']!=sha(proof['program']) or start['params_sha256']!=sha(actual)
                    or start['role']!=base['data']['role'] or start['source_rows']!=base['data']['rows']
                    or start['preprocessing_sha256']!=base['preprocessing_sha256']
                    or start['component_key']!=sha(dict(request=origin_key,member=i,effective_rows=start['effective_rows_sha256'],
                                  effective_labels=start['effective_labels_sha256'],seed=seed+i,params=actual))
                    or (start['ordinal'],start['component_key'],start['reserved_scalar_trees'],start['phase'])!=
                       (end['ordinal'],end['component_key'],end['actual_scalar_trees'],end['phase'])
                    or end['actual_scalar_trees']<=0):
                raise ValueError('Unmatched original native component')
        models[key]=proof['model_sha256']
    if any(proofs[e['cache_key']]['family']!=e['family'] or proofs[e['cache_key']]['TRAIN']['rows']!=e['rows'] for e in hits):
        raise ValueError('Reused family differs from its cache hit')
    for e in events:
        if e['event']=='MUTATION_AUDIT' and e['decision'] in ('ACCEPT','ROLLBACK'):
            cmp=e['comparison']
            for side in ('parent','child'):
                binding=cmp[side+'_context']['shared_acquisition'];key=binding['acquisition_sha256']
                if models.get(key)!=e[side+'_model_sha256'] or proofs[key]['provider']!=binding['provider']:
                    raise ValueError('Reused mutation weights or provider changed')
    # A selected or retained phase view must have appeared in the same call.
    identity=digest(packet)
    if identity not in models.values():raise ValueError('Saved weights have no completed origin')
    for key in models:
        proof=proofs[key]
        if models[key]==identity and (packet['family'],packet['task'],packet['genome'],packet['params'])!=(proof['family'],proof['task'],proof['program'],proof['parameters']):
            raise ValueError('Saved learner differs from its completed origin')


def validate_recorded_selection(report):
    """Check the meaning of recorded decisions,not future predictive validity.

    Reuse the unchanged SEARCH rule on recorded paired losses and prediction
    identities. No targets are read and no new decision is made. Older chains
    without paired audits retain their explicitly weaker evidence scope.
    """
    from .product_quality import structural_decision,relative_loss_reduction
    events=report['events'];pending={};anchors={};branch=None;paired=legacy=0
    _validate_event_order(events, completed=report.get('status')=='COMPLETED')
    baseline=None;trials=[];selection=None;selected_branch=None
    engine_sha256 = task = initial_family = None
    acquisitions = set()
    for event in events:
        kind=event['event']
        if kind=='CALL_STARTED':
            engine_sha256=event['engine_sha256']
        elif kind=='RESOURCE_PLAN':
            classes=event['plan'].get('classes')
            if type(classes) is int and classes > 0:
                task='regression' if classes==1 else 'binary' if classes==2 else 'multiclass'
        elif kind=='INITIAL_PROGRAM':initial_family=event['family']
        elif kind in ('NATIVE_FIT_STARTED','CACHE_HIT'):
            acquisitions.add((event['family'],event['cache_key']))
        elif kind=='TEMPORARY_PARENT_BRANCH_STARTED':branch=(event['family'],event['branch'])
        elif kind=='TEMPORARY_PARENT_BRANCH_COMPLETED':
            retained=anchors.get(branch)
            if retained is not None and retained!=(event['model_sha256'],event['SEARCH']):raise ValueError('Temporary branch does not retain its recorded SEARCH result')
            branch=None
        elif kind=='SINGLE_FINAL_PARENT_SELECTED':
            selected_branch=next((key for key in anchors if key is not None and key[0]==event['family']),None)
        elif kind=='MUTATION_AUDIT'and event['decision']in('ACCEPT','ROLLBACK'):
            comparison=event['comparison']
            required={'parent_loss','child_loss','parent_prediction_sha256','child_prediction_sha256','minimum_improvement'}
            if type(comparison)is dict and required<=set(comparison):
                if 'admission_shadow'in comparison:
                    from .experimental_admission import validate_shadow
                    validate_shadow(comparison['admission_shadow'],dict(generation=event['generation'],
                        parent_model_sha256=event['parent_model_sha256'],child_model_sha256=event['child_model_sha256'],
                        SEARCH_identity_sha256=sha(comparison['SEARCH']),
                        parent_prediction_sha256=comparison['parent_prediction_sha256'],child_prediction_sha256=comparison['child_prediction_sha256']))
                    shadow_result=comparison['admission_shadow']['result']
                    if (shadow_result['rows'],shadow_result['parent_loss'],shadow_result['child_loss'])!=(comparison['SEARCH']['rows'],comparison['parent_loss'],comparison['child_loss']):raise ValueError('Shadow observations do not match the actual paired SEARCH')
                decision,reason,margin=structural_decision(comparison['parent_loss'],comparison['child_loss'],comparison['parent_prediction_sha256'],comparison['child_prediction_sha256'])
                if (event['decision'],event['reason'],comparison['minimum_improvement'])!=(decision,reason,margin):raise ValueError('Recorded mutation contradicts the paired SEARCH rule')
                if {'parent_context','child_context','shared_acquisition','shared_backend_bindings'} & comparison.keys():
                    left,right=comparison.get('parent_context'),comparison.get('child_context')
                    family=branch[0] if branch is not None else initial_family
                    if not paired_training_contexts(left,right,task=task,family=family,
                            parent_program=event['parent_program'],child_program=event['child_program'],
                            parameters=comparison.get('parameters'),engine_sha256=engine_sha256):
                        raise ValueError('Recorded structural comparison is not paired')
                    if 'shared_acquisition' in left:
                        if any(k not in comparison or comparison[k]!=v for k,v in left.items()):
                            raise ValueError('Recorded parent context differs from the SEARCH receipt')
                        bindings=[ctx['shared_acquisition'] for ctx in (left,right)]
                        if any((family,b['acquisition_sha256']) not in acquisitions for b in bindings):
                            raise ValueError('Structural acquisition missing from the producing call')
                        if 'shared_backend_bindings' in comparison and comparison['shared_backend_bindings']!=[sha(b) for b in bindings]:
                            raise ValueError('Recorded backend binding changed')
                    elif 'shared_acquisition' in comparison or 'shared_backend_bindings' in comparison:
                        raise ValueError('Shared acquisition missing from recorded training contexts')
                if 'loss_reduction'in comparison and comparison['loss_reduction']!=comparison['parent_loss']-comparison['child_loss']:raise ValueError('Recorded SEARCH difference is inconsistent')
                if 'relative_loss_reduction'in comparison and comparison['relative_loss_reduction']!=relative_loss_reduction(comparison['parent_loss'],comparison['child_loss']):raise ValueError('Recorded relative SEARCH difference is inconsistent')
                key=(branch,event['generation'],event['parent_model_sha256'],event['child_model_sha256'])
                if key in pending:raise ValueError('Duplicate paired mutation receipt')
                pending[key]=event
        elif kind=='MUTATION':
            key=(branch,event['generation'],event['parent_sha256'],event['child_sha256']);audit=pending.pop(key,None)
            if audit is not None:
                c=audit['comparison']
                if (event['decision'],event['parent_SEARCH'],event['child_SEARCH'])!=(audit['decision'],c['parent_loss'],c['child_loss']):raise ValueError('Mutation transition does not match its paired audit')
                paired+=1
            else:legacy+=1
            previous=anchors.get(branch)
            if previous is not None and previous!=(event['parent_sha256'],event['parent_SEARCH']):raise ValueError('Broken retained parent or SEARCH loss after a mutation')
            if event['decision']not in('ACCEPT','ROLLBACK'):raise ValueError('Explicit structural decision required')
            anchors[branch]=(event['child_sha256'],event['child_SEARCH'])if event['decision']=='ACCEPT'else(event['parent_sha256'],event['parent_SEARCH'])
        elif kind=='NUMERIC_BASELINE':
            baseline=event;anchor=anchors.get(selected_branch if selected_branch is not None else None)
            if anchor is not None and event['SEARCH']!=anchor[1]:raise ValueError('Numerical baseline does not match the accepted structural parent')
        elif kind=='OPTUNA_COMPLETE':trials.append(event)
        elif kind=='NUMERIC_SELECTION'and baseline is not None:
            candidates=[(baseline['SEARCH'],baseline['parameters'])]+[(e['SEARCH'],e['parameters'])for e in trials]
            # Stable first minimum preserves the baseline on ties,then the first
            # retained trial. This is the existing strict-improvement policy.
            expected=min(candidates,key=lambda v:v[0])
            if (event['baseline_SEARCH'],event['baseline_parameters'])!=(baseline['SEARCH'],baseline['parameters'])or(event['retained_SEARCH'],event['retained_parameters'])!=expected:
                raise ValueError('Recorded numerical selection does not retain its best completed configuration')
            selection=event
        elif kind=='FINAL_MODEL'and selection is not None:
            if event['SEARCH_primary_before_refit']!=selection['retained_SEARCH']:raise ValueError('Final pre-refit loss does not match numerical selection')
    if report.get('status')=='COMPLETED'and pending:raise ValueError('Completed fit has an unpaired structural audit')
    return dict(status='RECORDED_SELECTION_SEMANTICS_VERIFIED',paired_mutations=paired,legacy_unpaired_mutations=legacy,
                independent_generalization=False,scope='Recorded deterministic decisions and ancestry only;not target re-evaluation or statistical qualification')
