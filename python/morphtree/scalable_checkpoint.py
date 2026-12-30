"""Local atomic fitted-state checkpoints. Recovery never resumes training."""
import hashlib
import itertools
import json
import os
from pathlib import Path
import shutil
import stat
import tempfile
import time

from .artifact_paths import local_artifact_path
from .persistence import atomic_text, decode_json_bytes, LoadLimits, read_regular_bytes
from .scalable_receipts import verify
from .temporary import directory as bounded_directory


def _checkpoint_path(path):
    path = Path(path)
    if os.name == "nt" and path.drive.startswith("\\\\"):
        return path  # Preserve explicit device/UNC path handling.
    return local_artifact_path(path)


def _safe_directory(path):
    path = _checkpoint_path(Path(path).absolute())
    # Resolving only the last component silently accepts a redirected parent.
    # Inspect each component without following links before resolving the path.
    for component in (path,*path.parents):
        try:info=component.lstat()
        except FileNotFoundError:continue
        if stat.S_ISLNK(info.st_mode)or getattr(info,'st_file_attributes',0)&0x400:
            raise ValueError('Checkpoint directory and ancestors cannot be links or reparse points')
    if not path.is_dir():
        raise ValueError('Checkpoint parent directory must exist')
    return path.resolve()


def checkpoint_parent(value,*,create=False):
    """Validate the destination before learning;create only at publication."""
    if value is None:return None
    if value=='auto':
        parent=_safe_directory(tempfile.gettempdir())/'morphtree-checkpoints'
        if create:parent.mkdir(exist_ok=True)
        else:
            try:parent.lstat()
            except FileNotFoundError:return parent
    else:parent=Path(value)
    return _safe_directory(parent)


def _workspace(value, resources):
    estimate = 8192
    pending = [iter((value,))]
    count = 0
    while pending:
        try:
            node = next(pending[-1])
        except StopIteration:
            pending.pop()
            continue
        count += 1
        estimate += 512
        if isinstance(node, str):
            estimate += len(node) * 32
        elif isinstance(node, dict):
            pending.append(iter(node.items()))
        elif isinstance(node, (list, tuple)):
            pending.append(iter(node))
        if count % 128 == 0:
            resources.reserve(estimate, 'Durable checkpoint workspace')
    resources.reserve(estimate, 'Durable checkpoint workspace')
    return estimate



def portable_checkpoint_report(report):
    """Keep immutable checkpoint references without persisting local directories."""
    snapshot = {key: value for key, value in report.items() if key != 'checkpoint_directory'}
    for key in ('checkpoint', 'selection_checkpoint'):
        pointer = snapshot.get(key)
        if type(pointer) is dict and 'directory' in pointer:
            snapshot[key] = {field: value for field, value in pointer.items() if field != 'directory'}
    return snapshot


def commit(estimator, model, classes, resources, *, final):
    from .scalable import digest
    if estimator.checkpoint_dir is None:
        return None
    report = estimator.last_attempt_
    events = report['events']
    verify(events)
    source_role='TRAIN'
    if final:
        if report['status'] != 'COMPLETED' or events[-1]['event'] != 'FINAL_MODEL':
            raise ValueError('Final checkpoint requires completed finalization')
        if type(events[-1]['refit_full'])is not bool:
            raise ValueError('Final checkpoint requires the actual retained-model role')
        from .scalable_receipts import validate_selected_parameters
        from .refit_safety import validate_selected_weights
        validate_selected_parameters(report,model)
        validate_selected_weights(report,model)
        # A complete procedure may retain TRAIN through its explicit refit
        # guard. Constructor intent is not the provenance of the saved weights.
        source_role='TRAIN_FULL'if events[-1]['refit_full']else'TRAIN'
    elif digest(model) != report['last_verified_anchor']['model_sha256']:
        raise ValueError('Checkpoint must match verified TRAIN anchor')
    wanted = {event['parent_sha256'] for event in events if event['event'] == 'DIAGNOSIS'}
    evidence = getattr(estimator, 'diagnostic_profiles_', {})
    resources.reserve(8192, 'Refit configuration header before copying')
    constructor = estimator._constructor_state()
    template = dict(model=model, classes=classes, constructor=constructor, constructor_sha256=digest(constructor), report=portable_checkpoint_report({k: v for k, v in report.items() if k != 'checkpoint' and (final or k != 'selection_checkpoint')}), evidence=dict(diagnostic_profiles={key: evidence[key] for key in wanted}))
    estimate = _workspace(template, resources)
    # The envelope owns its report and evidence mappings. Nested values are
    # read synchronously to encode the immutable checkpoint.
    packet = template
    packet['schema'] = 'SCALABLE_PRIVATE_MODEL_3'
    if not final:
        packet['report']['status'] = 'PRESERVED_VERIFIED_TRAIN_ANCHOR_NOT_FINAL_REFIT'
    packet['receipt_sha256'] = digest(packet['report'])
    text = json.dumps(packet, sort_keys=True, allow_nan=False) + '\n'
    resources.reserve(estimate + len(text) * 8, 'Encoded durable checkpoint workspace')
    directory = getattr(estimator, '_active_checkpoint_dir_', None)
    if directory is None:
        parent = checkpoint_parent(estimator.checkpoint_dir,create=True)
        # Account for the existing eight-character suffix before exclusive creation.
        workspace_parent = _checkpoint_path(parent / 'fit-00000000').parent
        directory = Path(bounded_directory(prefix='fit-', dir=workspace_parent))
        estimator._active_checkpoint_dir_ = directory
        estimator._checkpoint_sequence_ = 0
    directory = _safe_directory(directory)
    report['checkpoint_directory'] = str(directory)
    if shutil.disk_usage(directory).free < len(text) * 4 + 8192:
        raise OSError('Insufficient free disk for atomic checkpoint; previous model preserved')
    name = f"model-{estimator._checkpoint_sequence_:04d}.json"
    target = _checkpoint_path(directory / name)
    if target.exists():
        raise FileExistsError('An existing fitted checkpoint cannot be overwritten')
    # Reserve the number before publishing. A later write can fail after the
    # model has become visible. Keep that immutable file and allow the next
    # publication to use a fresh number, even when a pointer still names the
    # previous successful checkpoint.
    estimator._checkpoint_sequence_ += 1
    atomic_text(target, text, replace_existing=False)
    record = dict(schema='SCALABLE_CHECKPOINT_POINTER_1', path=name, sha256=hashlib.sha256(text.encode('ascii')).hexdigest(), call_id=events[0]['call_id'], source_role=source_role, final=final)
    if not final:
        atomic_text(_checkpoint_path(directory / 'SELECTED.json'), json.dumps(record, sort_keys=True) + '\n')
    atomic_text(_checkpoint_path(directory / 'CURRENT.json'), json.dumps(record, sort_keys=True) + '\n')
    receipt = dict(directory=str(directory), **record)
    report['checkpoint'] = receipt
    if not final:
        report['selection_checkpoint'] = receipt
    if final:
        estimator.checkpoint_path_ = str(target)
    return receipt


def read_pointer(directory, resources, *, stage='current'):
    if type(stage) is not str or stage not in ('current', 'selected'):
        raise ValueError('Checkpoint stage must be current or selected')
    directory = _safe_directory(directory)
    pointer = _checkpoint_path(directory / ('CURRENT.json' if stage == 'current' else 'SELECTED.json'))
    if pointer.is_symlink():
        raise ValueError('Checkpoint pointer cannot be a link')
    raw = read_regular_bytes(pointer,8192)
    record = decode_json_bytes(raw, LoadLimits(max_bytes=8192), reserve=resources.reserve)
    required = {'schema', 'path', 'sha256', 'call_id', 'source_role', 'final'}
    if set(record) != required or record['schema'] != 'SCALABLE_CHECKPOINT_POINTER_1':
        raise ValueError('Exact checkpoint pointer schema required')
    name = record['path']
    if type(name) is not str or not name.startswith('model-') or not name.endswith('.json'):
        raise ValueError('Checkpoint pointer must name a local numbered model')
    digits = name[6:-5]
    # :04d is a minimum writer width,not a maximum sequence length. Keep
    # canonical ASCII numbering and reject traversal/non-writer spellings.
    if (len(digits) < 4 or not digits.isascii() or not digits.isdigit()
            or len(digits) > 4 and digits.startswith('0')):
        raise ValueError('Checkpoint pointer must name a local numbered model')
    if type(record['sha256']) is not str or len(record['sha256']) != 64 or any(c not in '0123456789abcdef' for c in record['sha256']) or type(record['call_id']) is not str or not record['call_id'] or type(record['final']) is not bool or record['source_role'] not in ('TRAIN', 'TRAIN_FULL') or not record['final'] and record['source_role'] != 'TRAIN':
        raise ValueError('Invalid checkpoint identity or source role')
    if stage == 'selected' and record['final']:
        raise ValueError('Selected checkpoint must be a verified TRAIN anchor')
    target = _checkpoint_path(directory / name)
    if target.is_symlink():
        raise ValueError('Checkpoint model must be a local regular file')
    parent = target.resolve().parent
    # At the Windows length boundary only the child may need an extended spelling.
    if parent != directory and (os.name != 'nt' or not parent.samefile(directory)):
        raise ValueError('Checkpoint model must be a local regular file')
    return target, record


class CompletedFamilyJournal:
    """Bounded, Python-only storage for explicitly authorized acquisition replay.

    The caller supplies verified digest pins from the earlier execution.
    An existing file without a pin is never silently reused or retrained.
    The fit retains control of preprocessing, the search and all new work.
    """

    def __init__(self, directory, classes, resources, *, max_bytes, max_entries, pins=None):
        if type(max_bytes) is not int or max_bytes < 1 or type(max_entries) is not int or max_entries < 1:
            raise ValueError('Positive completed-family journal limits required')
        self.directory = _safe_directory(directory)
        self.classes = list(classes)
        self.resources = resources
        self.max_bytes = max_bytes
        self.max_entries = max_entries
        self.pins = {} if pins is None else dict(pins)
        if len(self.pins) > max_entries or any(not self._hex(sha) for sha in self.pins.values()):
            raise ValueError('Invalid completed-family journal index')
        self.bytes = 0
        for key in self.pins:
            path = self._path(key)
            self.bytes += self._regular_size(path)
            if self.bytes > self.max_bytes:
                raise ValueError('Completed-family journal exceeds byte limit')
        self.hits = set()

    @staticmethod
    def _hex(value):
        return type(value) is str and len(value) == 64 and all(char in '0123456789abcdef' for char in value)

    def _path(self, key):
        if not self._hex(key):
            raise ValueError('Exact acquisition identity required')
        return _safe_directory(self.directory) / f'{key}.json'

    @staticmethod
    def _regular_size(path):
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
            raise ValueError('Completed-family artifact must be a regular local file')
        return info.st_size

    @staticmethod
    def _validate(key, model, context, origin):
        from .scalable import _ENGINE_SHA256, digest
        from .scalable_receipts import validate_completed_origin

        binding = context.get('shared_acquisition')
        if (type(binding) is not dict or set(binding) != {'schema', 'acquisition_sha256', 'provider'}
                or binding['schema'] != 'SHARED_ACQUISITION_BACKEND_1'
                or binding['provider'] != {'implementation': 'python'} or digest(binding) != key):
            raise ValueError('Acquisition journal requires an exact Python provider')
        if (validate_completed_origin(origin, binding['acquisition_sha256'], _ENGINE_SHA256) != digest(model)
                or (origin['task'], origin['family'], origin['program'], origin['parameters'])
                != (model['task'], model['family'], model['genome'], model['params'])
                or any(context[name] != origin[name] for name in ('TRAIN', 'seed', 'preprocessing_sha256'))
                or origin['provider'] != binding['provider']):
            raise ValueError('Completed-family artifact differs from its physical origin')

    def get(self, key, *, phase):
        from .growth_program import GrowthProgram, execution_evidence
        from .scalable import _decode_family_packet, _shared_members_match
        from .scalable_receipts import encoder_digest

        path = self._path(key)
        if key not in self.pins:
            try:
                path.lstat()
            except FileNotFoundError:
                if len(self.pins) >= self.max_entries:
                    raise ValueError('Completed-family journal exceeds entry limit')
                return None
            raise ValueError('Unpinned completed-family artifact')
        size = self._regular_size(path)
        self.resources.reserve(size, 'Completed-family immutable snapshot')
        raw = read_regular_bytes(path, min(self.max_bytes, size))
        if hashlib.sha256(raw).hexdigest() != self.pins[key]:
            raise ValueError('Completed-family digest mismatch')
        row = decode_json_bytes(raw, LoadLimits(max_bytes=self.max_bytes), reserve=self.resources.reserve)
        fields = {'schema', 'classes', 'model', 'context', 'origin'}
        schema = row.get('schema') if type(row) is dict else None
        frontier = schema == 'SCALABLE_COMPLETED_FAMILY_FRONTIER_2'
        expected = fields | {'frontier_plans'} if frontier else fields
        if (schema not in ('SCALABLE_COMPLETED_FAMILY_1', 'SCALABLE_COMPLETED_FAMILY_FRONTIER_2')
                or set(row) != expected or row['classes'] != self.classes):
            raise ValueError('Completed-family schema or class labels differ')
        self._validate(key, row['model'], row['context'], row['origin'])
        model = _decode_family_packet(row['model'], self.classes, self.resources, 262144, report=None)
        if not _shared_members_match(model, {'implementation': 'python'}):
            raise ValueError('Completed-family replay requires the explicit Python backend')
        if encoder_digest(model.encoder) != row['context']['preprocessing_sha256']:
            raise ValueError('Completed-family encoder differs from the original preprocessing')
        for member, start in zip(model.models, row['origin']['events'][::2], strict=True):
            member.seed = start['seed']
        if frontier:
            instructions = model.genome.growth_program
            plans = row['frontier_plans']
            if (not instructions or not GrowthProgram.parse(instructions).kind.startswith('frontier')
                    or type(plans) is not list or len(plans) != len(model.models)
                    or any(type(receipts) is not list or len(receipts) != len(member.trees)
                           for member, receipts in zip(model.models, plans))):
                raise ValueError('Completed Frontier plan roster differs from its fitted trees')
            for member, receipts in zip(model.models, plans, strict=True):
                self.resources.check()
                for tree, receipt in zip(member.trees, receipts, strict=True):
                    tree.plan_receipt = receipt
            try:
                execution_evidence(model.models)
            except (IndexError, KeyError, TypeError, ValueError) as error:
                raise ValueError('Invalid completed Frontier plan evidence') from error
            self.resources.check()
        model._comparison_context = row['context']
        model._completed_origin = row['origin']
        self.hits.add(key)
        return model

    def put(self, key, family, *, phase):
        from .growth_program import GrowthProgram, execution_evidence

        path = self._path(key)
        if key in self.pins or len(self.pins) >= self.max_entries:
            raise ValueError('Completed-family journal cannot replace or exceed its index')
        try:
            path.lstat()
        except FileNotFoundError:
            pass
        else:
            raise FileExistsError('Completed-family artifacts cannot be overwritten')
        model = family.packet()
        context, origin = family._comparison_context, family._completed_origin
        self._validate(key, model, context, origin)
        row = dict(schema='SCALABLE_COMPLETED_FAMILY_1', classes=self.classes,
                   model=model, context=context, origin=origin)
        instructions = family.genome.growth_program
        if instructions and GrowthProgram.parse(instructions).kind.startswith('frontier'):
            execution_evidence(family.models)
            row['schema'] = 'SCALABLE_COMPLETED_FAMILY_FRONTIER_2'
            row['frontier_plans'] = [[tree.plan_receipt for tree in member.trees] for member in family.models]
        estimate = _workspace(row, self.resources)
        text = json.dumps(row, sort_keys=True, allow_nan=False) + '\n'
        data = text.encode('ascii')
        self.resources.reserve(estimate + 8*len(data), 'Completed-family serialization workspace')
        if self.bytes + len(data) > self.max_bytes:
            raise ValueError('Completed-family journal exceeds byte limit')
        atomic_text(path, text, replace_existing=False)
        self.pins[key] = hashlib.sha256(data).hexdigest()
        self.bytes += len(data)


def continue_frozen_bag(spec, expected_sha256, encoded, labels, *, identity, directory,
                        pins, new_members, max_bytes, resources, prefix_view=False):
    """Run a bounded prefix or suffix of an exact Python Bag training fragment.

    A Bag member is a one-tree booster over the standard ordered bootstrap.
    Pass that member's inputs to the frozen trainer and retain the original
    physical receipts. A seal grants reuse of an exact prefix only. An explicit
    prefix view predicts with the verified prefix denominator and does not
    mark the planned larger procedure as complete.
    """
    from array import array
    from dataclasses import asdict, replace
    from .family_training import member_inputs
    from .native_lab_backend import _ACTIVE, _PYTHON
    from .scalable import Family, _decode_family_packet, digest
    from .scalable_data import Encoded, Encoder
    from .scalable_receipts import data_identity, encoder_digest
    from .source_markers import controlled_source
    from .training_fragment import _validate, train_encoded_fragment

    if type(prefix_view) is not bool:
        raise ValueError('Explicit boolean Bag prefix view required')
    if (type(spec) is not dict or digest(spec) != expected_sha256 or spec.get('family') != 'bag'
            or _ACTIVE.get() is not _PYTHON):
        raise ValueError('Exact frozen Bag and explicit Python backend required')
    genome, params = _validate(spec)
    if spec['seed'] + params.n_estimators - 1 >= 2**32:
        raise ValueError('All Bag member seeds must fit the frozen trainer seed range')
    if (not isinstance(encoded, Encoded) or not isinstance(labels, array) or not len(labels)
            or len(labels) != len(encoded) or controlled_source(encoded)
            or controlled_source(encoded.source) or controlled_source(labels)):
        raise ValueError('Aligned, authorized compact TRAIN inputs required')
    typecodes = ('d',) if spec['task'] == 'regression' else ('I', 'Q', 'q')
    if labels.typecode not in typecodes:
        raise ValueError('Task-compatible compact labels required')
    encoder = Encoder.from_state(spec['encoder'], resources)
    preprocessing = encoder_digest(encoder)
    original = dict(data=data_identity(encoded.source, labels, 'TRAIN'), preprocessing_sha256=preprocessing)
    if original != identity:
        raise ValueError('Frozen Bag source or preprocessing differs')
    expected = encoder.transform(encoded.source)
    if (expected.order, expected.maps, expected._nominal_sizes) != (
            encoded.order, encoded.maps, encoded._nominal_sizes):
        raise ValueError('Encoded TRAIN differs from the frozen encoder')
    if (type(pins) is not list or len(pins) > params.n_estimators
            or any(not CompletedFamilyJournal._hex(pin) for pin in pins)
            or type(new_members) is not int or not 0 <= new_members <= params.n_estimators - len(pins)
            or type(max_bytes) is not int or max_bytes < 1):
        raise ValueError('Explicit bounded Bag member prefix and budget required')
    directory = _safe_directory(directory)
    total_bytes = sum(CompletedFamilyJournal._regular_size(directory/f'member-{n:04}.json')
                      for n in range(len(pins)))
    if total_bytes > max_bytes:
        raise ValueError('Bag member journal exceeds byte limit')
    records, members, completed = [], [], list(pins)
    end = len(pins) + new_members
    inputs = member_inputs('bag', spec['task'], params, spec['seed'], encoded.source,
                           labels, encoder, encoded, resources.check)
    for member, actual, table, subset in itertools.islice(inputs, end):
        path = _safe_directory(directory)/f'member-{member:04}.json'
        member_spec = dict(spec, family='boost', parameters=asdict(actual), seed=spec['seed']+member)
        member_identity = dict(data=data_identity(table.source, subset, 'TRAIN'), preprocessing_sha256=preprocessing)
        context = dict(family_sha256=expected_sha256, source=original, ordinal=member,
                       member_spec_sha256=digest(member_spec), member_identity=member_identity)
        if member < len(pins):
            size = CompletedFamilyJournal._regular_size(path)
            resources.reserve(size, 'Completed Bag member snapshot')
            raw = read_regular_bytes(path, min(max_bytes, size))
            if hashlib.sha256(raw).hexdigest() != pins[member]:
                raise ValueError('Completed Bag member digest mismatch')
            row = decode_json_bytes(raw, LoadLimits(max_bytes=max_bytes), reserve=resources.reserve)
            if (set(row) != {'schema', 'context', 'model', 'events'} or row['schema'] != 'SCALABLE_BAG_MEMBER_1'
                    or row['context'] != context):
                raise ValueError('Completed Bag member has a different training context')
            proof = _bag_member_origin(member_spec, member_identity, row['model'], row['events'])
            family = _decode_family_packet(row['model'], spec['classes'], resources, 262144, report=None)
            records.append(dict(member=member, action='REUSED', component_key=proof['component_key'],
                                original_trees=proof['actual_scalar_trees']))
        else:
            try:
                path.lstat()
            except FileNotFoundError:
                pass
            else:
                raise ValueError('Unsealed Bag member must not be overwritten')
            resources.check()
            seconds = resources.deadline - time.monotonic()
            fitted = train_encoded_fragment(member_spec, digest(member_spec), table, subset,
                                            identity=member_identity, memory_budget=resources.bytes_limit,
                                            time_budget=seconds, check=resources.check)
            family = fitted.model_
            packet, events = family.packet(), fitted.report_['events']
            proof = _bag_member_origin(member_spec, member_identity, packet, events)
            row = dict(schema='SCALABLE_BAG_MEMBER_1', context=context, model=packet, events=events)
            estimate = _workspace(row, resources)
            text = json.dumps(row, sort_keys=True, allow_nan=False) + '\n'
            data = text.encode('ascii')
            resources.reserve(estimate + 8*len(data), 'Completed Bag member serialization')
            if total_bytes + len(data) > max_bytes:
                raise ValueError('Bag member journal exceeds byte limit')
            atomic_text(path, text, replace_existing=False)
            completed.append(hashlib.sha256(data).hexdigest())
            total_bytes += len(data)
            records.append(dict(member=member, action='TRAINED', component_key=proof['component_key'],
                                original_trees=proof['actual_scalar_trees']))
        members.append(family.models[0])
    complete = end == params.n_estimators
    model = None
    if complete or (prefix_view and end):
        attained = params if complete else replace(params, n_estimators=end)
        model = Family(spec['task'], genome, attained, encoder, members, 'bag')
    return model, dict(pins=completed, components=records, complete=complete)


def _bag_member_origin(spec, identity, model, events):
    """Verify one real physical acquisition, including its inputs and weights."""
    from .scalable import digest
    from .scalable_receipts import validate_completed_origin

    if (model.get('task'), model.get('family'), model.get('genome'), model.get('params'), model.get('encoder')) != (
            spec['task'], 'boost', spec['genome'], spec['parameters'], spec['encoder']):
        raise ValueError('Saved Bag member differs from the frozen member specification')
    verify(events)
    engine = spec['runtime_manifest_sha256']
    if events[0]['engine_sha256'] != engine or events[-1]['event'] != 'FINAL_MODEL':
        raise ValueError('Completed Bag member requires the exact runtime and a final receipt')
    work = [event for event in events if event['event'] in ('NATIVE_FIT_STARTED', 'NATIVE_FIT_COMPLETED')]
    if len(work) != 2 or work[0]['phase'] != 'FROZEN_TRAIN':
        raise ValueError('Completed Bag member requires one physical acquisition')
    proof = dict(engine_sha256=engine, provider={'implementation': 'python'}, TRAIN=identity['data'],
                 preprocessing_sha256=identity['preprocessing_sha256'], seed=spec['seed'],
                 task=spec['task'], family='boost', program=spec['genome'], parameters=spec['parameters'],
                 model_sha256=digest(model), events=work)
    validate_completed_origin(proof, work[0]['cache_key'], engine)
    return work[1]
