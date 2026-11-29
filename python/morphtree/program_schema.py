"""Typed program sidecars;existing model/genome/export identities stay unchanged."""
from pathlib import Path
from dataclasses import asdict
import hashlib,json

SCHEMA='MORPHTREE_TRAINING_PROGRAM_1'

def _canonical(value):return json.dumps(value,sort_keys=True,allow_nan=False,separators=(',',':')).encode()

def describe(spec):
    from .config import AlgorithmGenome,HyperParams,validate_task_genome
    from .growth_program import GrowthProgram
    if type(spec)is not dict or set(spec)!={'task','family','genome','parameters','seed'}:raise ValueError('Exact native frozen-program spec required')
    if spec['task']not in('regression','binary','multiclass')or spec['family']not in('boost','bag')or type(spec['seed'])is not int:raise ValueError('Supported native task/family and integer seed required')
    raw=_canonical(spec)
    if len(raw)>65536:raise ValueError('Bounded executable program metadata required')
    clean=json.loads(raw);genome=AlgorithmGenome(**clean['genome']);validate_task_genome(clean['task'],genome);parameters=HyperParams(**clean['parameters'])
    if genome.to_dict()!=clean['genome']:raise ValueError('Descriptor requires explicit canonical genome fields;legacy defaults must be expanded explicitly')
    if set(clean['parameters'])!=set(asdict(parameters)):raise ValueError('Descriptor requires every numerical parameter explicitly;implicit defaults do not identify a frozen learner')
    growth=GrowthProgram.parse(genome.growth_program)if genome.growth_program else None
    grammar=dict(genome='ALGORITHM_GENOME_1',split='SPLIT_PROGRAM_1',
        growth='ORDINARY_GROWTH_1'if growth is None else growth.instructions()[0])
    program_hash=hashlib.sha256(raw).hexdigest()
    value=dict(schema=SCHEMA,product_version='2.2.0',grammar=grammar,program=clean,
        program_sha256=program_hash,scope='Frozen native learner only;not its adaptive discovery or admission procedure')
    value['descriptor_sha256']=hashlib.sha256(_canonical(value)).hexdigest();return value

def validate(value):
    if type(value)is not dict or set(value)!={'schema','product_version','grammar','program','program_sha256','scope','descriptor_sha256'}or value.get('schema')!=SCHEMA:raise ValueError('Known exact program-descriptor version required')
    if describe(value['program'])!=value:raise ValueError('Program grammar,identity or descriptor integrity differs')
    return value

def save(value,path):
    from .artifact_paths import local_artifact_path
    from .persistence import atomic_text
    validate(value);raw=_canonical(value)+b'\n'
    if len(raw)>65536:raise ValueError('Bounded round-trippable program descriptor required')
    p=local_artifact_path(path);atomic_text(Path(p),raw.decode())
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def load(path,*,sha256=None):
    from .artifact_paths import local_artifact_path
    from .persistence import read_regular_bytes
    raw=read_regular_bytes(local_artifact_path(path),65536)
    if sha256 is not None and hashlib.sha256(raw).hexdigest()!=sha256:raise ValueError('Changed program descriptor')
    # Reject duplicate JSON keys rather than silently canonicalizing them.
    def unique(items):
        value={}
        for key,item in items:
            if key in value:raise ValueError('Duplicate descriptor key')
            value[key]=item
        return value
    value=json.loads(raw,object_pairs_hook=unique,parse_constant=lambda _:(_ for _ in()).throw(ValueError('Finite descriptor values required')))
    return validate(value)
