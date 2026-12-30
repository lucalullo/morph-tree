"""Typed program sidecars;existing model/genome/export identities stay unchanged."""
from pathlib import Path
from dataclasses import fields
import hashlib,json

SCHEMA='MORPHTREE_TRAINING_PROGRAM_1'
MAX_DESCRIPTOR_BYTES = 65536

def _canonical(value):
    # Bound malformed in-memory inputs before the encoder builds an escaped
    # copy. The descriptor only nests dictionaries and flat instruction lists.
    remaining = MAX_DESCRIPTOR_BYTES

    def check(node, depth):
        nonlocal remaining
        if depth > 4:
            raise ValueError('Program descriptor exceeds its schema depth')
        if isinstance(node, dict):
            minimum = max(2, 5 * len(node) + 1)
        elif isinstance(node, (tuple, list)):
            minimum = max(2, 2 * len(node) + 1)
        elif isinstance(node, str):
            minimum = len(node) + 2
        elif isinstance(node, int):
            minimum = max(1, node.bit_length() // 4)
        else:
            minimum = 1
        if minimum > remaining:
            raise ValueError('Bounded executable program metadata required')
        if isinstance(node, dict):
            remaining -= 2 + max(0, len(node) - 1) + len(node)
            for key, item in node.items():
                check(key, depth + 1)
                check(item, depth + 1)
        elif isinstance(node, (tuple, list)):
            remaining -= 2 + max(0, len(node) - 1)
            for item in node:
                check(item, depth + 1)
        else:
            remaining -= minimum

    check(value, 0)
    try:
        raw = json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()
    except TypeError as exc:
        raise ValueError('Program descriptor requires JSON metadata') from exc
    if len(raw) > MAX_DESCRIPTOR_BYTES:
        raise ValueError('Bounded executable program metadata required')
    return raw

def describe(spec):
    """Describe a frozen learner using the current producer version."""
    from . import __version__

    return _describe(spec, __version__)


def _describe(spec, product_version):
    from .config import AlgorithmGenome, HyperParams, validate_task_genome
    from .growth_program import GrowthProgram

    if type(spec) is not dict or spec.keys() != {'task', 'family', 'genome', 'parameters', 'seed'}:
        raise ValueError('Exact native frozen-program spec required')
    if (spec['task'] not in ('regression', 'binary', 'multiclass')
            or spec['family'] not in ('boost', 'bag') or type(spec['seed']) is not int):
        raise ValueError('Supported native task/family and integer seed required')
    if type(spec['genome']) is not dict or type(spec['parameters']) is not dict:
        raise ValueError('Program genome and numerical parameters must be JSON objects')
    raw = _canonical(spec)
    clean = json.loads(raw)
    if clean['genome'].keys() - {field.name for field in fields(AlgorithmGenome)}:
        raise ValueError('Unknown program genome field')
    if clean['parameters'].keys() != {field.name for field in fields(HyperParams)}:
        raise ValueError('Descriptor requires every numerical parameter explicitly;implicit defaults do not identify a frozen learner')
    genome = AlgorithmGenome(**clean['genome'])
    validate_task_genome(clean['task'], genome)
    if genome.to_dict() != clean['genome']:
        raise ValueError('Descriptor requires explicit canonical genome fields;legacy defaults must be expanded explicitly')
    HyperParams(**clean['parameters'])
    growth=GrowthProgram.parse(genome.growth_program)if genome.growth_program else None
    grammar=dict(genome='ALGORITHM_GENOME_1',split='SPLIT_PROGRAM_1',
        growth='ORDINARY_GROWTH_1'if growth is None else growth.instructions()[0])
    program_hash=hashlib.sha256(raw).hexdigest()
    value=dict(schema=SCHEMA,product_version=product_version,grammar=grammar,program=clean,
        program_sha256=program_hash,scope='Frozen native learner only;not its adaptive discovery or admission procedure')
    payload = _canonical(value)
    checksum = hashlib.sha256(payload).hexdigest()
    # The canonical object gains one top-level field, and save adds a newline.
    field_bytes = len(b',"descriptor_sha256":""\n') + len(checksum)
    if len(payload) + field_bytes > MAX_DESCRIPTOR_BYTES:
        raise ValueError('Bounded round-trippable program descriptor required')
    value['descriptor_sha256'] = checksum
    return value

def validate(value):
    if (type(value) is not dict
            or value.keys() != {'schema','product_version','grammar','program','program_sha256','scope','descriptor_sha256'}
            or value['schema'] != SCHEMA):
        raise ValueError('Known exact program-descriptor version required')
    from . import __version__

    producer = value['product_version']
    if type(producer) is not str or producer not in ('2.2.0', __version__):
        raise ValueError('Unsupported program descriptor producer version')
    if _describe(value['program'], producer) != value:
        raise ValueError('Program grammar, identity or descriptor integrity differs')
    return value

def save(value,path):
    from .artifact_paths import local_artifact_path
    from .persistence import atomic_text
    validate(value);raw=_canonical(value)+b'\n'
    if len(raw)>MAX_DESCRIPTOR_BYTES:raise ValueError('Bounded round-trippable program descriptor required')
    p=local_artifact_path(path);atomic_text(Path(p),raw.decode())
    return hashlib.sha256(raw).hexdigest()

def load(path,*,sha256=None):
    from .artifact_paths import local_artifact_path
    from .persistence import LoadLimits, decode_json_bytes, read_regular_bytes

    raw = read_regular_bytes(local_artifact_path(path), MAX_DESCRIPTOR_BYTES)
    if sha256 is not None and hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError('Changed program descriptor')
    value = decode_json_bytes(raw, LoadLimits(max_bytes=MAX_DESCRIPTOR_BYTES))
    return validate(value)
