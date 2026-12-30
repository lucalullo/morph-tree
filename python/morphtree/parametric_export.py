"""Bounded numerical-family contracts for ordinary standalone trainers.

An empty registry grants no new qualification. A future authenticated paired
study must bind the structural family,current executable AST,primitive bundle,
shared member recipe and declared numerical domain. Exact historical keys
remain a separate admission path.
"""
from dataclasses import asdict
from pathlib import Path
import ast
import hashlib
import json
import struct
import sys

SCHEMA='P12_ORDINARY_PARAMETER_FAMILIES_1'
SCHEMA_V2='P12_ORDINARY_PARAMETER_FAMILIES_2'
STUDY_V2='P12_ORDINARY_MEMBER_ROUND_STUDY_2'
# Three preserved V1 rows,24 ordinary,12 frontier and5 typed V2 descriptors.
# Keep finite envelopes;the old schema1 byte/entry bounds stay131072/24.
V2_MAX_ENTRIES=56
V2_MAX_BYTES=524288
TYPED_V2_BRANCHES=frozenset(('typed','typed_bins8'))
COMPOSITION_BRANCHES=('ordinary_capacity','frontier_capacity','atomic_capacity','typed_capacity')
DOMAIN=dict(l2=dict(min=.1,max=10.),min_samples_leaf=dict(min=2,max=8),
            seed=dict(min=0,max=2**32-1))


def _sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def descriptor(spec):
    from .config import AlgorithmGenome,HyperParams,validate_task_genome
    if type(spec)is not dict or set(spec)!={'task','family','genome','parameters','seed'}:
        raise ValueError('Exact frozen ordinary-program fields required')
    if spec['task']not in('regression','binary','multiclass')or spec['family']not in('boost','bag'):
        raise ValueError('Supported ordinary task and family required')
    if type(spec['seed'])is not int or not 0<=spec['seed']<2**32:
        raise ValueError('A seed in the declared parametric domain is required')
    genome=AlgorithmGenome(**spec['genome'])
    validate_task_genome(spec['task'],genome)
    base=AlgorithmGenome()
    allowed=base.to_dict()
    allowed['growth_policy']=genome.growth_policy
    allowed['split_program']=list(genome.split_program)
    if (genome.growth_policy not in('leafwise','depthwise')or
            tuple(genome.split_program)not in(('OBJECTIVE_GAIN',),('OBJECTIVE_GAIN','BALANCE','MUL'))or
            genome.to_dict()!=allowed):
        raise ValueError('Only the ordinary reachable structural grammar is in this family contract')
    parameters=asdict(HyperParams(**spec['parameters']))
    baseline=asdict(HyperParams(n_estimators=2,learning_rate=1.,max_bins=15,
        max_depth=3,max_leaves=5,min_samples_leaf=4,row_fraction=1.,feature_fraction=1.))
    fixed={k:v for k,v in parameters.items()if k not in('l2','min_samples_leaf')}
    if fixed!={k:v for k,v in baseline.items()if k not in('l2','min_samples_leaf')}:
        raise ValueError('Other numerical settings require a separately qualified family')
    if not .1<=parameters['l2']<=10. or not 2<=parameters['min_samples_leaf']<=8:
        raise ValueError('Parameters lie outside the frozen Optuna numerical domain')
    family=dict(task=spec['task'],family=spec['family'],genome=genome.to_dict(),
        fixed_parameters=fixed,numerical_domain=json.loads(json.dumps(DOMAIN)))
    return dict(schema=SCHEMA,family_sha256=_sha(family),**family)


def registry(root):
    from .persistence import read_regular_bytes
    try:raw=read_regular_bytes(root/'parametric_training_qualification.json',V2_MAX_BYTES)
    except FileNotFoundError:return dict(schema=SCHEMA,entries={})
    value=json.loads(raw)
    if type(value)is not dict:
        raise ValueError('Bounded versioned ordinary-family qualification registry required')
    if value.get('schema')==SCHEMA:
        if (len(raw)>131072 or set(value)!={'schema','entries'}
                or type(value['entries'])is not dict or len(value['entries'])>24):
            raise ValueError('Bounded versioned ordinary-family qualification registry required')
    elif value.get('schema')==SCHEMA_V2:
        if(set(value)!={'schema','entries','studies'}or type(value['entries'])is not dict
                or len(value['entries'])>V2_MAX_ENTRIES or type(value['studies'])is not dict or len(value['studies'])>11):
            raise ValueError('Bounded single-registry V2 study and family entries required')
    else:raise ValueError('Unsupported ordinary-family qualification registry schema')
    return value


def native_paths(root):
    tree=ast.parse((root/'scalable.py').read_text('utf8'))
    facade=next(node for node in tree.body if isinstance(node,ast.ClassDef)and node.name=='_Scalable')
    implementation=next(node for node in facade.body if isinstance(node,ast.FunctionDef)and node.name=='_fit')
    acquire=next(node for node in ast.walk(implementation)if isinstance(node,ast.FunctionDef)and node.name=='acquire')
    fragment=ast.parse((root/'training_fragment.py').read_text('utf8'))
    trainer=next(node for node in fragment.body if isinstance(node,ast.FunctionDef)and node.name=='train_encoded_fragment')
    def identity(node):return hashlib.sha256(ast.dump(node,include_attributes=False).encode()).hexdigest()
    for node in (acquire,trainer):
        if sum(isinstance(value,ast.Call)and isinstance(value.func,ast.Name)and value.func.id=='member_inputs'for value in ast.walk(node))!=1:
            raise ValueError('Both native fit entry points must use the shared member recipe')
    return dict(native_fit_path_sha256=identity(acquire),native_fragment_path_sha256=identity(trainer))


def _hash(value):
    return type(value)is str and len(value)==64 and all(c in'0123456789abcdef'for c in value)


def evidence(root,description,identity):
    registered=registry(root);row=registered['entries'].get(description['family_sha256'])
    if row is None:return None
    if description.get('schema')==SCHEMA:return validate_certificate(root,description,identity,row)
    if description.get('schema')==SCHEMA_V2:
        if registered['schema']!=SCHEMA_V2:return None
        study=registered['studies'].get(row.get('shared_study_sha256'))if type(row)is dict else None
        return validate_certificate_v2(root,description,identity,row,study)
    raise ValueError('Unsupported ordinary-family descriptor schema')


def validate_certificate(root,description,identity,row):
    """Validate a completed study proposal without mutating the live registry."""
    keys={'descriptor','primitive_bundle_sha256','executable_ast_sha256','member_recipe_sha256',
          'native_fit_path_sha256','native_fragment_path_sha256',
          'environment','anchors','qualification_scope','study_receipt_sha256'}
    if type(row)is not dict or set(row)!=keys or row['descriptor']!=description:
        raise ValueError('Parametric qualification must bind the full structural and numerical contract')
    if (not all(_hash(row[k])for k in('primitive_bundle_sha256','executable_ast_sha256','member_recipe_sha256','native_fit_path_sha256','native_fragment_path_sha256','study_receipt_sha256'))
            or type(row['qualification_scope'])is not str or not row['qualification_scope']):
        raise ValueError('Authenticated family qualification identities required')
    # A family claim requires the two parameter/seed boundaries and an actual
    # interior paired run. Numerical identity remains distinct per exported SPEC.
    anchors=row['anchors']
    if type(anchors)is not list or not 3<=len(anchors)<=16:
        raise ValueError('Boundary and interior authentic paired anchors are required')
    observed=set()
    for anchor in anchors:
        if (type(anchor)is not dict or set(anchor)!={'spec','program_sha256','parity_receipt_sha256','reference_export_sha256','actual_packet_receipt_sha256','isolated_retrain_parity','persistence_exact'}
                or not all(_hash(anchor[k])for k in('program_sha256','parity_receipt_sha256','reference_export_sha256','actual_packet_receipt_sha256'))
                or anchor['isolated_retrain_parity']is not True or anchor['persistence_exact']is not True
                or descriptor(anchor['spec'])!=description or _sha(anchor['spec'])!=anchor['program_sha256']):
            raise ValueError('A paired anchor is outside the qualified parameter family')
        p=anchor['spec']['parameters']
        observed.add((p['l2'],p['min_samples_leaf'],anchor['spec']['seed']))
    if ((.1,2,0)not in observed or (10.,8,2**32-1)not in observed or
            not any(.1<x<10. and 2<=y<=8 and 0<z<2**32-1 for x,y,z in observed)):
        raise ValueError('Both domain boundaries and an interior anchor must be genuinely trained')
    current=dict(primitive_bundle_sha256=identity['primitive_bundle_sha256'],
        executable_ast_sha256=identity['executable_ast_sha256'],
        member_recipe_sha256=hashlib.sha256((root/'family_training.py').read_bytes()).hexdigest(),**native_paths(root))
    if any(row[k]!=v for k,v in current.items()):return None
    import numpy as np
    environment=dict(platform=sys.platform,pointer_bits=struct.calcsize('P')*8,
        python='.'.join(map(str,sys.version_info[:3])),numpy=np.__version__,backend='explicit Python')
    if row['environment']!=environment:return None
    return dict(row,qualification_scope=row['qualification_scope'],family_sha256=description['family_sha256'])


def descriptor_v2(spec):
    """Bounded frozen learners;this never certifies their adaptive selection.

    Preserve ordinary V2 descriptor identities. Composed variants use the same
    modern native primitives,not historical capsule equivalence assumptions.
    """
    if type(spec)is not dict or set(spec)!={'task','family','genome','parameters','seed'}:
        raise ValueError('Exact frozen ordinary-program fields required')
    if type(spec['parameters'])is not dict:raise ValueError('Typed numerical parameters required')
    n=spec['parameters'].get('n_estimators')
    if type(n)is not int or not 1<=n<=4096:raise ValueError('V2 estimator count must be in[1,4096]')
    if type(spec['genome'])is dict and spec['genome'].get('growth_program'):
        return _growth_descriptor_v2(spec)
    if spec['parameters'].get('max_bins')==8:
        return _ordinary_minimum_descriptor_v2(spec)
    old=descriptor(dict(spec,parameters=dict(spec['parameters'],n_estimators=2)))
    fixed={key:value for key,value in old['fixed_parameters'].items()if key!='n_estimators'}
    domain=dict(n_estimators=dict(min=1,max=4096),**json.loads(json.dumps(DOMAIN)))
    family=dict(task=old['task'],family=old['family'],genome=old['genome'],
                fixed_parameters=fixed,numerical_domain=domain)
    return dict(schema=SCHEMA_V2,family_sha256=_sha(family),**family)


def _ordinary_minimum_descriptor_v2(spec):
    from .config import HyperParams
    parameters=asdict(HyperParams(**spec['parameters']))
    shape=(parameters['max_depth'],parameters['max_leaves'])
    if shape not in ((1,2),(2,3),(2,4)):
        raise ValueError('Outside the declared ordinary minimum geometry')
    expected=asdict(HyperParams(n_estimators=1,learning_rate=1.,max_bins=8,
        max_depth=shape[0],max_leaves=shape[1],min_samples_leaf=4,row_fraction=1.,feature_fraction=1.))
    if parameters!=expected:
        raise ValueError('Outside the fixed ordinary minimum parameters')
    base=descriptor(dict(spec,parameters=dict(parameters,n_estimators=2,max_bins=15,max_depth=3,max_leaves=5)))
    if shape==(2,4):
        if base['genome']['growth_policy']!='leafwise' or base['genome']['split_program']!=['OBJECTIVE_GAIN']:
            raise ValueError('Four-leaf ordinary minimum requires the unmodified leafwise gain programme')
        return _residual_minimum_descriptor('ordinary_bins8_four_leaves',parameters,
            [{'depth':2,'leaves':4,'growth':'leafwise','split':['OBJECTIVE_GAIN']}])
    if shape==(1,2) and base['genome']['growth_policy']!='leafwise':
        raise ValueError('Depthwise is not a distinct reachable minimum-depth programme')
    family=dict(contract_kind='ordinary_bins8_minimum',task_domain=['regression','binary','multiclass'],
        family_domain=['boost','bag'],growth_policies_by_shape={'1/2':['leafwise'],'2/3':['leafwise','depthwise']},
        split_programs=[['OBJECTIVE_GAIN'],['OBJECTIVE_GAIN','BALANCE','MUL']],
        parameters_except_shape={k:v for k,v in expected.items()if k not in ('max_depth','max_leaves')},
        numerical_domain=dict(seed=DOMAIN['seed']),input_contract=dict(features=3,types=['numeric'],
            missing='forbidden',finite_covariates_required=True,successful_complete_execution_required=True))
    return dict(schema=SCHEMA_V2,family_sha256=_sha(family),**family)


def _growth_descriptor_v2(spec):
    from .config import AlgorithmGenome,HyperParams,validate_task_genome
    from .growth_program import GrowthProgram
    if (spec['task']not in('regression','binary','multiclass')or spec['family']not in('boost','bag')
            or type(spec['seed'])is not int or not 0<=spec['seed']<2**32):
        raise ValueError('Supported native task/family and seed domain required')
    genome=AlgorithmGenome(**spec['genome']);validate_task_genome(spec['task'],genome)
    program=GrowthProgram.parse(genome.growth_program)
    frontier=program.kind in('frontier2','frontier3')
    base=AlgorithmGenome(growth_policy='composed',growth_program=program.instructions())
    if frontier and spec['parameters'].get('max_bins')==8:
        parameters=asdict(HyperParams(**spec['parameters']))
        leaves=parameters['max_leaves']
        allowed=(('frontier2',3),('frontier2',4),('frontier3',4))
        choices=('gain32','partitions32')
        if genome!=base or program.root_selection not in choices or (program.kind,leaves)not in allowed:
            raise ValueError('Outside the declared Frontier minimum programme')
        expected=asdict(HyperParams(n_estimators=1,learning_rate=1.,max_bins=8,
            max_depth=2,max_leaves=leaves,min_samples_leaf=4,row_fraction=1.,feature_fraction=1.))
        if parameters!=expected:
            raise ValueError('Outside the fixed Frontier minimum parameters')
        return _residual_minimum_descriptor('frontier_bins8_minimum',parameters,
            [{'kind':kind,'depth':2,'leaves':leaves,'root_choices':list(choices)} for kind,leaves in allowed])
    if genome!=base or program.root_selection!=('partitions32'if frontier else'gain32'):
        raise ValueError('V2 requires canonical defaults and partition frontier or original typed geometry')
    parameters=asdict(HyperParams(**spec['parameters']))
    if not .1<=parameters['l2']<=10. or not 2<=parameters['min_samples_leaf']<=8:
        raise ValueError('Parameters lie outside the frozen numerical domain')
    leaves=parameters['max_leaves']
    typed_bins=8 if not frontier and parameters['max_bins']==8 else 15
    if not frontier:
        if (spec['task']!='regression'or spec['family']!='boost'or parameters['n_estimators']!=1
                or leaves not in ((3,4)if program.kind=='compose'else(program.splits+1,))):
            raise ValueError('Typed contract requires its original regression/Boost/one-tree profile')
    baseline=asdict(HyperParams(n_estimators=2 if frontier else 1,learning_rate=1.,max_bins=typed_bins,
        max_depth=3 if frontier else 2,max_leaves=5 if frontier else leaves,min_samples_leaf=4,
        row_fraction=1.,feature_fraction=1.))
    varying=('n_estimators','l2','min_samples_leaf')if frontier else('l2','min_samples_leaf')
    fixed={key:value for key,value in parameters.items()if key not in varying}
    if fixed!={key:value for key,value in baseline.items()if key not in varying}:
        raise ValueError('Other composed numerical settings need a separate qualification')
    domain=json.loads(json.dumps(DOMAIN))
    if frontier:domain=dict(n_estimators=dict(min=1,max=4096),**domain)
    if frontier:
        family=dict(contract_kind='frontier',task=spec['task'],family=spec['family'],
            genome=genome.to_dict(),fixed_parameters=fixed,numerical_domain=domain,
            input_contract=dict(features=dict(min=1,max=64),types=['numeric','nominal'],
                missing='native',successful_complete_execution_required=True))
    else:
        # The descriptor binds a finite grammar;the actual SPEC keeps every
        # canonical operand. Equality follows from the same function at the
        # same operands,not from assumed feature/branch symmetry under ties.
        genes=genome.to_dict();genes.pop('growth_program')
        geometry={}if program.kind.startswith('atomic')else dict(root=[0,1,2],branch=['LEFT','RIGHT'],
            refine=[0,1,2],refine_differs_from_root=True)
        if program.kind=='extend':geometry.update(extension=[0,1,2],extension_differs_from_root=True)
        family=dict(contract_kind='typed_bins8' if typed_bins==8 else 'typed',task='regression',family='boost',genome=genes,
            growth_program_contract=dict(kind=program.kind,geometry=geometry),
            fixed_parameters=fixed,numerical_domain=domain,
            input_contract=dict(features=3,types=['numeric'],missing='forbidden',
                finite_covariates_required=True,successful_complete_execution_required=True,
                extension_requires_executable_two_cut_prefix=program.kind=='extend'))
    return dict(schema=SCHEMA_V2,family_sha256=_sha(family),**family)


def _contract_kind(description):
    return description.get('contract_kind','ordinary')


def _residual_minimum_descriptor(branch,parameters,programmes):
    domain=dict(contract_kind=branch,task_domain=['regression','binary','multiclass'],
        family_domain=['boost','bag'],programmes=programmes,
        parameters_except_shape={k:v for k,v in parameters.items()if k not in ('max_depth','max_leaves')},
        numerical_domain=dict(seed=DOMAIN['seed']),input_contract=dict(features=3,types=['numeric'],
            missing='forbidden',finite_covariates_required=True,successful_complete_execution_required=True))
    return dict(schema=SCHEMA_V2,family_sha256=_sha(domain),**domain)


def composition_descriptor(spec):
    """Describe a complete frozen Python member program in the native grammar.

    Numerical controls are checked by the same HyperParams type shipped in
    the primitive bundle. A structural contract alone grants no eligibility.
    """
    from .config import AlgorithmGenome,HyperParams,validate_task_genome
    from .growth_program import GrowthProgram
    if (type(spec)is not dict or set(spec)!={'task','family','genome','parameters','seed'}
            or spec['family'] not in ('boost','bag') or type(spec['seed'])is not int or not 0<=spec['seed']<2**32
            or type(spec['parameters'])is not dict or type(spec['genome'])is not dict):
        raise ValueError('Canonical task, family, seed, genome and numerical fields required')
    try:
        genome=AlgorithmGenome(**spec['genome'])
        parameters=HyperParams(**spec['parameters'])
    except TypeError as error:
        raise ValueError('Unknown frozen program fields') from error
    validate_task_genome(spec['task'],genome)
    if asdict(parameters)!=spec['parameters'] or genome.to_dict()!=spec['genome']:
        raise ValueError('Complete canonical frozen program required')
    features=dict(types=['numeric','nominal'],missing='native',count='positive supported width')
    if not genome.growth_program:
        base=AlgorithmGenome(growth_policy=genome.growth_policy,split_program=genome.split_program)
        if (genome!=base or genome.growth_policy not in ('leafwise','depthwise')
                or genome.split_program not in (('OBJECTIVE_GAIN',),('OBJECTIVE_GAIN','BALANCE','MUL'))):
            raise ValueError('Outside the ordinary automatic structural grammar')
        branch='ordinary_capacity'
    else:
        program=GrowthProgram.parse(genome.growth_program)
        if genome!=AlgorithmGenome(growth_policy='composed',growth_program=program.instructions()) or parameters.feature_fraction!=1.:
            raise ValueError('Composed export requires the canonical all-feature growth programme')
        features['count']=dict(min=1,max=64)
        if program.kind.startswith('frontier'):
            if not (2<=parameters.max_depth<=16 and 3<=parameters.max_leaves<=31):
                raise ValueError('Outside the executable Frontier geometry')
            branch='frontier_capacity'
        else:
            leaves=(3,4) if program.kind=='compose' else (program.splits+1,)
            if parameters.max_depth!=2 or parameters.max_leaves not in leaves:
                raise ValueError('Outside the executable atomic geometry')
            features['types']=['numeric']
            if program.kind in ('compose','extend'):
                if spec['family']=='boost' and parameters.n_estimators!=1:
                    raise ValueError('Typed geometry requires one tree per native member round')
                features.update(count=3,missing='forbidden')
                branch='typed_capacity'
            else:
                branch='atomic_capacity'
    family=dict(contract_kind=branch,task_domain=['regression','binary','multiclass'],
        family_domain=['boost','bag'],numerical_domain=dict(seed=DOMAIN['seed'],
            parameters='canonical HyperParams from the bound native bundle, with executable geometry restrictions'),
        input_contract=features,scope='same raw TRAIN input and seed, complete explicit Python execution',
        program_contract='canonical automatic genome and native operand validation')
    return dict(schema=SCHEMA_V2,family_sha256=_sha(family),**family)


def descriptors(spec):
    """Legacy-first candidates;eligibility still requires actual evidence."""
    choices=[]
    try:choices.append(descriptor(spec))
    except ValueError:pass
    try:choices.append(descriptor_v2(spec))
    except ValueError:pass
    try:choices.append(composition_descriptor(spec))
    except ValueError:pass
    if not choices:raise ValueError('No declared ordinary parameter contract applies')
    return tuple(choices)


def selected_descriptor(spec,selected=None):
    choices=descriptors(spec)
    if selected is None:return choices[0]
    if type(selected)is not dict or not any(selected==item for item in choices):
        raise ValueError('Explicit parameter descriptor differs from the frozen SPEC')
    return dict(selected)


def equivalence_paths(root):
    """Executable/source bindings required by the reviewed induction proof."""
    tree=ast.parse((root/'scalable.py').read_text('utf8'))
    family=next(node for node in tree.body if isinstance(node,ast.ClassDef)and node.name=='Family')
    files=('booster.py','tree.py','growth_program.py','scalable_backend.py','scalable_data.py',
           'scalable_target.py','data.py','prepared_bins.py','frozen_template.py.txt')
    return dict(source_sha256={name:hashlib.sha256((root/name).read_bytes()).hexdigest()for name in files},
        family_ast_sha256=hashlib.sha256(ast.dump(family,include_attributes=False).encode()).hexdigest(),
        member_recipe_sha256=hashlib.sha256((root/'family_training.py').read_bytes()).hexdigest(),**native_paths(root))


def _current_environment():
    import numpy as np
    return dict(platform=sys.platform,pointer_bits=struct.calcsize('P')*8,
        python='.'.join(map(str,sys.version_info[:3])),numpy=np.__version__,backend='explicit Python')


def _v2_anchor_matrix(study):
    """Verify complete fixed branch matrices,not a selected lucky subset."""
    from .growth_program import GrowthProgram
    branch=study['contract_kind'];typed=branch in TYPED_V2_BRANCHES
    minimum=branch=='ordinary_bins8_minimum'
    residual=branch in ('ordinary_bins8_four_leaves','frontier_bins8_minimum')
    capacity=branch in COMPOSITION_BRANCHES
    counts=dict(ordinary=36,frontier=24,typed=20,typed_bins8=20,ordinary_bins8_minimum=36,
                ordinary_bins8_four_leaves=6,frontier_bins8_minimum=36,
                ordinary_capacity=24,frontier_capacity=24,atomic_capacity=12,typed_capacity=24)
    anchors=study['anchors']
    if branch not in counts or type(anchors)is not list or len(anchors)!=counts[branch]:
        raise ValueError('The complete branch-specific V2 matrix is required')
    keys={'kind','spec','program_sha256','parity_receipt_sha256','reference_export_sha256',
          'actual_packet_receipt_sha256','isolated_retrain_parity','persistence_exact'}
    middle=set();ends=set();programs=set();descriptions={}
    tasks=('regression','binary','multiclass');families=('boost','bag')
    for item in anchors:
        if(type(item)is not dict or set(item)!=keys
                or not all(_hash(item[key])for key in('program_sha256','parity_receipt_sha256','reference_export_sha256','actual_packet_receipt_sha256'))
                or item['isolated_retrain_parity']is not True or item['persistence_exact']is not True
                or _sha(item['spec'])!=item['program_sha256']or item['program_sha256']in programs):
            raise ValueError('Authentic isolated V2 anchor identities and exact parity are required')
        programs.add(item['program_sha256']);desc=(composition_descriptor if capacity else descriptor_v2)(item['spec'])
        if _contract_kind(desc)!=branch:raise ValueError('Anchor belongs to another V2 contract branch')
        descriptions[desc['family_sha256']]=desc
        spec=item['spec'];params=spec['parameters']
        if capacity:
            structural=(spec['task'],spec['family'],*_composition_cell(spec,branch))
            if item['kind']!='capacity' or structural in middle:
                raise ValueError('Each compositional capacity cell needs a distinct genuine pair')
            middle.add(structural)
            continue
        if residual:
            structural=(spec['task'],spec['family'])
            if branch=='frontier_bins8_minimum':
                program=GrowthProgram.parse(spec['genome']['growth_program'])
                structural+=(program.kind,params['max_leaves'],program.root_selection)
            if item['kind']!='minimum' or structural in middle:
                raise ValueError('Each residual minimum structural cell needs one genuine pair')
            middle.add(structural)
            continue
        if minimum:
            genome=spec['genome']
            structural=(spec['task'],spec['family'],params['max_depth'],params['max_leaves'],
                        genome['growth_policy'],tuple(genome['split_program']))
            if item['kind']!='minimum' or structural in middle:
                raise ValueError('Each ordinary minimum shape needs one genuine pair')
            middle.add(structural)
            continue
        genome=desc['genome']
        program=GrowthProgram.parse(spec['genome']['growth_program'])if branch!='ordinary'else None
        if branch=='ordinary':structural=(spec['task'],spec['family'],genome['growth_policy'],tuple(genome['split_program']))
        elif branch=='frontier':structural=(spec['task'],spec['family'],program.kind)
        else:
            shape=(program.kind,params['max_leaves'])
            operands=(()if program.kind.startswith('atomic')else(program.branch,)if program.kind=='compose'
                      else(program.branch,'same'if program.extension==program.refine else'other'))
            structural=shape+operands
        if item['kind']=='interior':
            if (params['n_estimators']!=(1 if typed else 2)or not .1<params['l2']<10.
                    or not 0<spec['seed']<2**32-1 or structural in middle):
                raise ValueError('Complete interior branch/operand coverage required')
            middle.add(structural)
        elif not typed and item['kind']in('N_LOW','N_HIGH'):
            expected=(1,.1,2,0)if item['kind']=='N_LOW'else(4096,10.,8,2**32-1)
            observed=(params['n_estimators'],params['l2'],params['min_samples_leaf'],spec['seed'])
            key=(spec['task'],spec['family'],item['kind'])
            base=(genome['growth_policy']=='leafwise'and tuple(genome['split_program'])==('OBJECTIVE_GAIN',)
                  if branch=='ordinary'else program.kind=='frontier2')
            if observed!=expected or not base or key in ends:
                raise ValueError('Exact N endpoint pairs for all six task/family combinations required')
            ends.add(key)
        elif typed and item['kind']in('NUMERIC_LOW','NUMERIC_HIGH'):
            expected=(.1,2,0)if item['kind']=='NUMERIC_LOW'else(10.,8,2**32-1)
            observed=(params['l2'],params['min_samples_leaf'],spec['seed'])
            key=shape+(item['kind'],)
            if observed!=expected or key in ends:raise ValueError('Both numeric endpoints for each typed shape required')
            ends.add(key)
        else:raise ValueError('Unknown V2 anchor role')
    if capacity:
        expected={(task,family,*cell) for task in tasks for family in families for cell in _composition_cells(branch)}
        if middle!=expected:raise ValueError('Incomplete compositional capacity matrix')
        return descriptions
    if residual:
        expected={(t,f,kind,leaves,root) for t in tasks for f in families
                  for kind,leaves in (('frontier2',3),('frontier2',4),('frontier3',4))
                  for root in ('gain32','partitions32')} if branch=='frontier_bins8_minimum' else {
                  (t,f) for t in tasks for f in families}
        if middle!=expected:raise ValueError('Incomplete residual minimum grammar matrix')
        return descriptions
    if minimum:
        expected={(t,f,depth,leaves,g,program) for t in tasks for f in families
                  for depth,leaves,policies in ((1,2,('leafwise',)),(2,3,('leafwise','depthwise')))
                  for g in policies for program in (('OBJECTIVE_GAIN',),('OBJECTIVE_GAIN','BALANCE','MUL'))}
        if middle!=expected:raise ValueError('Incomplete ordinary minimum grammar matrix')
        return descriptions
    if branch=='ordinary':
        expected_middle={(t,f,g,p)for t in tasks for f in families for g in('leafwise','depthwise')
                         for p in(('OBJECTIVE_GAIN',),('OBJECTIVE_GAIN','BALANCE','MUL'))}
    elif branch=='frontier':expected_middle={(t,f,p)for t in tasks for f in families for p in('frontier2','frontier3')}
    else:
        expected_middle={('atomic2',3),('atomic3',4)}
        expected_middle.update(('compose',leaves,b)for leaves in(3,4)for b in('LEFT','RIGHT'))
        expected_middle.update(('extend',4,b,e)for b in('LEFT','RIGHT')for e in('same','other'))
    expected_ends=({(t,f,k)for t in tasks for f in families for k in('N_LOW','N_HIGH')}
        if not typed else{(p,leaves,k)for p,leaves in(('atomic2',3),('atomic3',4),('compose',3),('compose',4),('extend',4))
                             for k in('NUMERIC_LOW','NUMERIC_HIGH')})
    if middle!=expected_middle or ends!=expected_ends:raise ValueError('Incomplete V2 branch/domain matrix')
    return descriptions


def _composition_cell(spec,branch):
    from .growth_program import GrowthProgram
    genome=spec['genome']
    if branch=='ordinary_capacity':
        return genome['growth_policy'],tuple(genome['split_program'])
    program=GrowthProgram.parse(genome['growth_program'])
    if branch=='frontier_capacity':
        return program.kind,program.root_selection
    if branch=='atomic_capacity':
        return (program.kind,)
    if program.kind=='compose':
        return program.kind,spec['parameters']['max_leaves']
    return program.kind,'same' if program.refine==program.extension else 'other'


def _composition_cells(branch):
    if branch=='ordinary_capacity':
        return {(growth,split) for growth in ('leafwise','depthwise')
                for split in (('OBJECTIVE_GAIN',),('OBJECTIVE_GAIN','BALANCE','MUL'))}
    if branch=='frontier_capacity':
        return {(kind,roots) for kind in ('frontier2','frontier3') for roots in ('gain32','partitions32')}
    if branch=='atomic_capacity':
        return {('atomic2',),('atomic3',)}
    return {('compose',3),('compose',4),('extend','same'),('extend','other')}


def validate_certificate_v2(root,description,identity,row,study):
    """A pending descriptor never becomes support without the complete study.

    The trusted distribution registry must carry actual isolated training
    receipt identities and a source-bound equivalence review. This validator
    checks the contract and bindings;hashes alone are not an independent
    scientific confirmation or a proof of receipt authorship.
    """
    if description.get('schema')!=SCHEMA_V2:raise ValueError('Explicit V2 descriptor required')
    keys={'descriptor','primitive_bundle_sha256','executable_ast_sha256','environment',
          'shared_study_sha256','study_receipt_sha256','qualification_scope'}
    if type(row)is not dict or set(row)!=keys or row['descriptor']!=description:
        raise ValueError('Exact V2 family certificate required')
    if(not all(_hash(row[key])for key in('primitive_bundle_sha256','executable_ast_sha256','shared_study_sha256','study_receipt_sha256'))
            or type(row['qualification_scope'])is not str or not 0<len(row['qualification_scope'])<=4096):
        raise ValueError('Bounded authentic V2 certificate identities required')
    if study is None:return None
    study_keys={'schema','contract_kind','environment','primitive_bundle_sha256','executable_ast_sha256','equivalence_paths',
                'proof_kind','equivalence_review_receipt_sha256','study_receipt_sha256','anchors'}
    if (type(study)is not dict or set(study)!=study_keys or study['schema']!=STUDY_V2
            or _sha(study)!=row['shared_study_sha256']or study['contract_kind']!=_contract_kind(description)
            or study['proof_kind']!='SAME_INPUT_COMPLETE_PYTHON_MEMBER_ROUND_INDUCTION_V1'
            or not all(_hash(study[key])for key in('primitive_bundle_sha256','executable_ast_sha256','equivalence_review_receipt_sha256','study_receipt_sha256'))):
        raise ValueError('An authenticated source-equivalence study must bind the entire V2 matrix')
    if (row['study_receipt_sha256']!=study['study_receipt_sha256']or row['environment']!=study['environment']
            or row['primitive_bundle_sha256']!=study['primitive_bundle_sha256']
            or row['executable_ast_sha256']!=study['executable_ast_sha256']):
        raise ValueError('Family and shared V2 study identities disagree')
    descriptions=_v2_anchor_matrix(study)
    if descriptions.get(description.get('family_sha256'))!=description:
        raise ValueError('V2 certificate descriptor differs from the canonical anchored family')
    if (study['equivalence_paths']!=equivalence_paths(root)
            or row['primitive_bundle_sha256']!=identity['primitive_bundle_sha256']
            or row['executable_ast_sha256']!=identity['executable_ast_sha256']
            or row['environment']!=_current_environment()):return None
    return dict(row,shared_study=study,family_sha256=description['family_sha256'])
