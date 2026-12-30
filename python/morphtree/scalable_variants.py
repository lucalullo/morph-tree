"""Retained genuine model variants. Never train or fabricate absent weights.

pure and tuned are verified TRAIN-stage models. selected is the default final
model, normally refitted on all eligible input. A bundle stores each distinct
weight packet once and the original fit history once; no dataset is embedded.
"""
import copy,hashlib,json
import math
from dataclasses import asdict,replace
from pathlib import Path
from .persistence import atomic_bytes

SCHEMA='SCALABLE_PRIVATE_VARIANTS_1'
NAMES=frozenset(('selected','pure','tuned'))
BASE_KEYS=frozenset(('schema','model','classes','report','receipt_sha256','evidence','constructor','constructor_sha256'))


def _role(report):
    if report.get('status')=='PRESERVED_VERIFIED_TRAIN_ANCHOR_NOT_FINAL_REFIT':return 'TRAIN'
    final=next((e for e in reversed(report.get('events',())) if e['event']=='FINAL_MODEL'),None)
    return 'TRAIN_FULL' if final and final['refit_full'] else 'TRAIN' if final else 'UNKNOWN'


def catalog(estimator):
    if not hasattr(estimator,'model_'):raise RuntimeError('Not fitted')
    if hasattr(estimator,'_retained_variants'):return estimator._retained_variants
    result={'selected':dict(model=estimator.model_,origin='SELECTED_FITTED_MODEL',source_role=_role(estimator.report_))}
    pure=getattr(estimator,'_research_structural_before_numeric',None)
    if pure is not None:
        result['pure']=dict(model=pure,origin='PRE_FINAL_NUMERIC_SEARCH',source_role='TRAIN')
        tuned=getattr(estimator,'_research_selected_before_refit',None)
        if tuned is not None and tuned is not pure:
            result['tuned']=dict(model=tuned,origin='POST_FINAL_NUMERIC_SEARCH',source_role='TRAIN')
    return result


def resolve(estimator,name):
    if type(name) is not str or name not in NAMES:raise ValueError('Variant must be selected, pure or tuned')
    if name=='selected':name=getattr(estimator,'_variant_selection','selected')
    variants=catalog(estimator)
    if name not in variants:raise ValueError('Variant has no retained genuine weights; no implicit training is performed')
    return name,variants[name]


def active_metadata(estimator):
    name,item=resolve(estimator,'selected')
    return dict(name=name,origin=item['origin'],source_role=item['source_role'],additional_training=False)


def describe(estimator):
    from .scalable import Family,digest
    from .autonomous_export import eligibility
    variants=catalog(estimator);estimator._serialization_resources('Variant inspection',families=[v['model'] for v in variants.values()])
    selected=resolve(estimator,'selected')[0]
    result={};admissions={}
    numerical=next((e.get('retained_parameters')for e in reversed(estimator.report_.get('events',()))if e['event']=='NUMERIC_SELECTION'),None)
    for name,v in variants.items():
        # Inspect the exact catalog entry,not the active-view alias named
        # "selected". Only metadata is copied;learned arrays stay shared/read-only.
        target=copy.copy(estimator);target._retained_variants=variants;target._variant_selection=name;target.model_=v['model']
        key=None
        if type(v['model'])is Family:
            parameters=asdict(v['model'].params)
            key=digest(dict(task=target.task_,family=v['model'].family,genome=v['model'].genome.to_dict(),parameters=parameters,
                            seed=target.report_.get('effective_seed',target.random_state),
                            selected_parameter_mismatch=name=='selected'and numerical is not None and numerical!=parameters))
        # A frozen learner certificate depends on the program,not which of
        # its genuine phase-weight packets is being inspected. Reuse only
        # within this call;no persistent or caller-supplied verification cache.
        if key is not None and key in admissions:admission=copy.deepcopy(admissions[key])
        else:
            admission=eligibility(target)
            if key is not None:admissions[key]=copy.deepcopy(admission)
        result[name]=dict(origin=v['origin'],source_role=v['source_role'],params=asdict(v['model'].params),model_sha256=digest(v['model'].packet()),
            exportable=admission['supported'],predictor_exportable=type(v['model'])is Family,
            training_source_supported=admission['source_supported'],training_qualified=admission['training_qualified'],
            training_qualification=admission['qualification'],training_qualification_scope=admission['qualification_scope'],
            training_export_block_reason=admission['reason'],
            export_admission_scope='Public trainer export requires exact authentic parity;private source generation and fitted predictor export are separate',
            is_selected=name==selected,additional_training=False)
    return result


def view(estimator,name):
    name,item=resolve(estimator,name);other=copy.copy(estimator)
    other._retained_variants=catalog(estimator);other._variant_selection=name
    other.model_=item['model'];other.best_family_=other.model_.family;other.best_params_=asdict(other.model_.params)
    return other


def _binding(selected,variants,models):
    return dict(selected_variant=selected,variants=variants,models=models)


def _structural_anchor(report, family):
    """Validate the chosen branch, not the last branch traversed in the log.

    Receipt hashes are verified by the bundle loader before this semantic check.
    A final selection is insufficient by itself: it must match the completed
    branch states, their retained mutation chains, and the recorded SEARCH rule.
    The original single-lineage validation remains unchanged.
    """
    events = report['events']
    selections = [e for e in events if e['event'] == 'SINGLE_FINAL_PARENT_SELECTED']
    branch_events = [e for e in events if e['event'] in (
        'TEMPORARY_PARENT_BRANCH_STARTED', 'TEMPORARY_PARENT_BRANCH_COMPLETED')]
    if not selections:
        if branch_events:
            raise ValueError('Temporary branches require a single final selection')
        history = [e for e in events if e['event'] == 'MUTATION']
        if not history:
            return None
        last = history[-1]
        return last['child_sha256'] if last['decision'] == 'ACCEPT' else last['parent_sha256']
    if len(selections) != 1:
        raise ValueError('Exactly one final temporary parent is required')
    selected = selections[0]
    completed = {}
    order = []
    active = None
    retained = None
    retained_risk = None
    selection_seen = False
    for event in events:
        kind = event['event']
        if kind == 'TEMPORARY_PARENT_BRANCH_STARTED':
            name = event['family']
            if (selection_seen or active is not None or name not in ('boost', 'bag')
                    or name in order or type(event['branch']) is not int
                    or event['branch'] != len(order)):
                raise ValueError('Distinct serial temporary branches required')
            order.append(name)
            active = (name, event['branch'])
            retained = None
            retained_risk = None
        elif kind == 'MUTATION':
            if active is None or selection_seen:
                raise ValueError('Mutation must belong to an active temporary branch')
            if retained is not None and event['parent_sha256'] != retained:
                raise ValueError('Broken retained mutation chain in temporary branch')
            if retained_risk is not None and event['parent_SEARCH'] != retained_risk:
                raise ValueError('Broken retained SEARCH chain in temporary branch')
            if event['decision'] not in ('ACCEPT', 'ROLLBACK'):
                raise ValueError('Explicit temporary-branch mutation decision required')
            retained = event['child_sha256'] if event['decision'] == 'ACCEPT' else event['parent_sha256']
            retained_risk = event['child_SEARCH'] if event['decision'] == 'ACCEPT' else event['parent_SEARCH']
        elif kind == 'TEMPORARY_PARENT_BRANCH_COMPLETED':
            if active != (event['family'], event['branch']):
                raise ValueError('Temporary branch completion must match its start')
            identity = event['model_sha256']
            if (type(identity) is not str or len(identity) != 64
                    or any(c not in '0123456789abcdef' for c in identity)
                    or retained is not None and identity != retained
                    or retained_risk is not None and event['SEARCH'] != retained_risk
                    or type(event['SEARCH']) not in (int, float) or not math.isfinite(event['SEARCH'])):
                raise ValueError('Completed temporary branch must retain its actual model')
            completed[event['family']] = event
            active = None
        elif kind == 'SINGLE_FINAL_PARENT_SELECTED':
            if (active is not None or selection_seen or len(completed) != len(order)
                    or type(event['branches']) is not int or event['branches'] != len(order)
                    or event['branches'] < 2 or event['ensemble'] is not False):
                raise ValueError('One program from all completed temporary branches required')
            winner = min(completed, key=lambda name: (completed[name]['SEARCH'], name))
            chosen = completed[winner]
            if (event['family'] != winner or event['model_sha256'] != chosen['model_sha256']
                    or event['SEARCH'] != chosen['SEARCH']):
                raise ValueError('Final temporary parent must match the unchanged SEARCH selection')
            selection_seen = True
    nomination = report.get('temporary_parents', {})
    if active is not None or not selection_seen or nomination.get('selected') != order:
        raise ValueError('Temporary-parent nomination and completed branches must agree')
    if selected['family'] != family.family:
        raise ValueError('Pure variant family must match the final temporary parent')
    from .scalable import digest
    if not any(e['event'] == 'PROGRAM_FROZEN' and e['sequence'] > selected['sequence']
               and e['genome_sha256'] == digest(family.genome.to_dict()) for e in events):
        raise ValueError('Chosen temporary parent program must be frozen before numeric training')
    return selected['model_sha256']


def save_bundle(estimator,path,variant,*,return_format='sha256'):
    from .scalable import Family,digest,verify_receipts
    if type(variant) is not str or variant not in NAMES|{'all'}:raise ValueError('Variant must be all, selected, pure or tuned')
    available=catalog(estimator)
    if variant=='all':names=list(available);selected=resolve(estimator,'selected')[0]
    else:selected=resolve(estimator,variant)[0];names=[selected]
    if any(type(available[name]['model'])is not Family for name in names):
        raise ValueError('This executable family needs its own faithful persistence format')
    # Preserve existing single-model formats for old objects without retained
    # phase weights; do not relabel their final model as an unrecorded pure fit.
    if names==['selected'] and set(available)=={'selected'}:return None
    res=estimator._serialization_resources('Variant bundle',families=[available[n]['model'] for n in names])
    verify_receipts(estimator.report_['events'])
    from .scalable_receipts import validate_recorded_selection
    validate_recorded_selection(estimator.report_)
    models={};variants={};family_identities={}
    for name in names:
        res.check();item=available[name];family=item['model']
        family_key=id(family)
        identity=family_identities.get(family_key)
        if identity is None:
            packet=family.packet();identity=digest(packet)
            models.setdefault(identity,packet)
            family_identities[family_key]=identity
        if name=='selected':
            from .scalable_receipts import validate_selected_parameters
            from .refit_safety import validate_selected_weights
            validate_selected_parameters(estimator.report_,models[identity])
            validate_selected_weights(estimator.report_,models[identity])
        variants[name]=dict(origin=item['origin'],source_role=item['source_role'],model_sha256=identity)
    primary=models.pop(variants[selected]['model_sha256'])
    constructor=estimator._constructor_state()
    from .scalable_checkpoint import portable_checkpoint_report
    saved_report=portable_checkpoint_report(estimator.report_)
    packet=dict(schema=SCHEMA,model=primary,classes=estimator.classes_,report=saved_report,receipt_sha256=digest(saved_report),
                evidence=dict(diagnostic_profiles=getattr(estimator,'diagnostic_profiles_',{})),constructor=constructor,constructor_sha256=digest(constructor),
                selected_variant=selected,variants=variants,models=models,variants_sha256=digest(_binding(selected,variants,models)))
    return write_model_packet(path, packet, res, return_format)


def write_model_packet(path, packet, resources, return_format):
    """Bind the receipt to the published bytes even if another writer replaces the file."""
    from .product_quality import SaveResult
    payload = (json.dumps(packet, sort_keys=True, allow_nan=False, ensure_ascii=True) + '\n').encode('ascii')
    description = 'Encoded unique-weight variant bundle' if 'variants' in packet else 'Serialized model'
    resources.reserve(len(payload) * 4, description)
    checksum = hashlib.sha256(payload).hexdigest()
    result = checksum
    if return_format == 'result':
        result = SaveResult('WRITTEN', str(Path(path).absolute()), 'json', packet['schema'],
                            tuple(packet.get('variants', ('selected',))), packet.get('selected_variant', 'selected'),
                            checksum, len(payload))
    atomic_bytes(Path(path), payload)
    return result


def restore_bundle(cls,packet,res,limit,file_sha256,expected_checksum_supplied,memory_budget):
    from .scalable import digest
    required=BASE_KEYS|{'selected_variant','variants','models','variants_sha256'}
    if set(packet)!=required or packet['schema']!=SCHEMA:raise ValueError('Exact variant bundle envelope required')
    variants=packet['variants'];models=packet['models'];selected=packet['selected_variant']
    if type(variants) is not dict or not variants or not set(variants)<=NAMES or type(models) is not dict or len(models)>2 or type(selected) is not str or selected not in variants:
        raise ValueError('Finite named retained variants required')
    if digest(_binding(selected,variants,models))!=packet['variants_sha256']:raise ValueError('Changed variant bundle identity')
    for name,item in variants.items():
        if type(item) is not dict or set(item)!={'origin','source_role','model_sha256'}:raise ValueError('Exact variant identity/role required')
        expected='SELECTED_FITTED_MODEL' if name=='selected' else 'PRE_FINAL_NUMERIC_SEARCH' if name=='pure' else 'POST_FINAL_NUMERIC_SEARCH'
        if item['origin']!=expected or item['source_role'] not in (('TRAIN','TRAIN_FULL','UNKNOWN') if name=='selected' else ('TRAIN',)):
            raise ValueError('Variant origin/source role mismatch')
        h=item['model_sha256']
        if type(h) is not str or len(h)!=64 or any(c not in '0123456789abcdef' for c in h):raise ValueError('Variant model digest required')
    primary=variants[selected]['model_sha256']
    if digest(packet['model'])!=primary:raise ValueError('Changed selected variant weights')
    if set(models)!={v['model_sha256'] for v in variants.values()}-{primary}:raise ValueError('Missing/unreferenced retained weight packet')
    if any(type(v) is not dict or digest(v)!=h for h,v in models.items()):raise ValueError('Changed retained variant weights')
    base={k:packet[k] for k in BASE_KEYS};base['schema']='SCALABLE_PRIVATE_MODEL_3'
    obj=cls._restore_packet(base,res,limit,file_sha256,expected_checksum_supplied,memory_budget)
    if 'selected' in variants and variants['selected']['source_role']!=_role(packet['report']):raise ValueError('Selected role must match original fit finalization')
    if 'selected'in variants:
        from .scalable_receipts import validate_selected_parameters
        from .refit_safety import validate_selected_weights
        selected_packet=packet['model']if variants['selected']['model_sha256']==primary else models[variants['selected']['model_sha256']]
        validate_selected_parameters(packet['report'],selected_packet)
        validate_selected_weights(packet['report'],selected_packet)
    families={primary:obj.model_}
    from .scalable import _decode_family_packet
    for identity,model in models.items():
        res.check();part=_decode_family_packet(model,packet['classes'],res,limit,report=packet['report'])
        if (part.task,part.family,part.genome)!=(obj.task_,obj.model_.family,obj.model_.genome):raise ValueError('Variant task/family/frozen program mismatch')
        if part.encoder.names!=obj.model_.encoder.names or [c['kind'] for c in part.encoder.columns]!=[c['kind'] for c in obj.model_.encoder.columns]:raise ValueError('Variant feature schema mismatch')
        families[identity]=part
    if 'tuned' in variants:
        identity=variants['tuned']['model_sha256'];family=families[identity]
        if identity!=packet['report'].get('last_verified_anchor',{}).get('model_sha256'):raise ValueError('Tuned weights must match retained TRAIN anchor')
        if not any(e['event']=='OPTUNA_COMPLETE' and e['parameters']==asdict(family.params) for e in packet['report']['events']):raise ValueError('Tuned variant needs a completed numerical trial')
    if 'pure' in variants:
        identity=variants['pure']['model_sha256'];family=families[identity]
        capacity=family.params if family.family=='boost' else replace(family.params,n_estimators=1,learning_rate=1.)
        report=packet['report']
        parameters=asdict(family.params)
        member_capacity=digest(asdict(capacity))
        origins=report.get('completed_acquisition_origins',{})
        screen=[event for event in report['events'] if event.get('phase')=='SCREEN' and event.get('family')==family.family]
        native=any(event['event']=='NATIVE_FIT_STARTED' and event['params_sha256']==member_capacity for event in screen)
        reused=any(event['event']=='CACHE_HIT'
                   and (origin:=origins.get(event['cache_key'])) is not None
                   and origin['parameters']==parameters
                   and origin['events'][0]['phase']=='SCREEN' for event in screen)
        if not native and not reused:raise ValueError('Pure variant needs qualified untuned capacity')
        expected=_structural_anchor(report,family)
        if expected is not None and identity!=expected:raise ValueError('Pure variant must match retained structural lineage')
    obj._retained_variants={name:dict(model=families[v['model_sha256']],origin=v['origin'],source_role=v['source_role']) for name,v in variants.items()}
    obj._variant_selection=selected;return obj
