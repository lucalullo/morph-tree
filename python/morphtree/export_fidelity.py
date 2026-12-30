"""Bind a parity claim to executable standalone code as well as primitives.

Historical refit certificates are reused,never manufactured or rerun. Changes
to comments or inert provenance do not change the executable AST identity.
"""
import ast,hashlib,json

_LITERALS={'SPEC','SOURCES','SOURCE_SHA256','EXPORT_MANIFEST','LICENSE_TEXT'}
EXACT_RUNTIME_QUALIFICATION='AUTHENTIC_EXACT_PROGRAM_PARITY_IN_DECLARED_RUNTIME'

def executable_identity(text):
    if type(text)is not str or len(text.encode('utf8'))>8*1024**2:raise ValueError('Bounded standalone source required')
    tree=ast.parse(text);literals={};nodes=[]
    for node in tree.body:
        if isinstance(node,ast.Assign)and len(node.targets)==1 and isinstance(node.targets[0],ast.Name)and node.targets[0].id in _LITERALS:
            key=node.targets[0].id
            if key in literals:raise ValueError('Duplicate frozen literal')
            literals[key]=ast.literal_eval(node.value)
        else:nodes.append(node)
    if set(literals)!=_LITERALS:raise ValueError('Exact frozen standalone literals required')
    spec,sources,hashes,manifest=(literals[k]for k in('SPEC','SOURCES','SOURCE_SHA256','EXPORT_MANIFEST'))
    if any(type(v)is not dict for v in(spec,sources,hashes,manifest))or set(sources)!=set(hashes):raise ValueError('Typed frozen source bundle required')
    if any(type(v)is not str or hashes[k]!=hashlib.sha256(v.encode('utf8')).hexdigest()for k,v in sources.items()):raise ValueError('Embedded primitive integrity')
    program=hashlib.sha256(json.dumps(spec,sort_keys=True,separators=(',',':')).encode('utf8')).hexdigest()
    bundle=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    if manifest.get('program_sha256')!=program or manifest.get('primitive_bundle_sha256')!=bundle:raise ValueError('Frozen program/bundle identity mismatch')
    code=hashlib.sha256(ast.dump(ast.Module(body=nodes,type_ignores=[]),include_attributes=False).encode()).hexdigest()
    return dict(program_sha256=program,primitive_bundle_sha256=bundle,executable_ast_sha256=code)

def authentic_fidelity(root,identity,evidence):
    """Exact current implementation match,not a new qualification inference."""
    from .persistence import read_regular_bytes
    value=json.loads(read_regular_bytes(root/'atomic_export_fidelity.json',65536))
    if type(value)is not dict or set(value)!={'schema','entries'}or value['schema']!='P12_AUTHENTIC_EXECUTION_IDENTITY_1':raise ValueError('Versioned exact standalone-code registry required')
    entries=value['entries']
    if type(entries)is not dict or len(entries)>64:raise ValueError('Bounded standalone-code registry')
    keys={'primitive_bundle_sha256','executable_ast_sha256','reference_export_sha256','reference_receipt_sha256'}
    for program,row in entries.items():
        if type(row)is not dict or set(row)!=keys:raise ValueError('Exact standalone-code qualification fields')
        if any(type(v)is not str or len(v)!=64 or any(c not in'0123456789abcdef'for c in v)for v in[program,*row.values()]):raise ValueError('SHA256 qualification identities required')
    row=entries.get(identity['program_sha256'])
    if evidence is None or row is None:return dict(status='UNKNOWN',matches=False,reason='NO_EXACT_AUTHENTIC_REFERENCE')
    expected=dict(primitive_bundle_sha256=identity['primitive_bundle_sha256'],executable_ast_sha256=identity['executable_ast_sha256'],
        reference_export_sha256=evidence['reference_export_sha256'],reference_receipt_sha256=evidence['parity_receipt_sha256'])
    matches=row==expected
    return dict(status='AUTHENTIC_CODE_IDENTITY_MATCH'if matches else'EXECUTABLE_CODE_CHANGED_PARITY_PENDING',matches=matches,
        reason='Exact executable AST,program,embedded primitives and authenticated historical refit reference'if matches else'Historical certificate does not bind this current executable template')


def ordinary_parity(root,identity,*,task,family):
    """Scoped ordinary-profile evidence; a working export alone is not parity."""
    from .persistence import read_regular_bytes
    try:raw=read_regular_bytes(root/'ordinary_training_qualification.json',65536)
    except FileNotFoundError:return None
    value=json.loads(raw)
    if type(value)is not dict or set(value)!={'schema','entries'}or value['schema']!='P12_ORDINARY_SCOPED_PARITY_1' or type(value['entries'])is not dict or len(value['entries'])>64:
        raise ValueError('Bounded exact ordinary-profile parity registry required')
    keys={'primitive_bundle_sha256','profile','task','family','training_rows','features','numeric_features','nominal_features','members','scalar_trees','isolated_retrain_parity','persistence_exact','reference_export_sha256','parity_receipt_sha256','actual_packet_receipt_sha256','qualification_scope'}
    for program,item in value['entries'].items():
        if type(item)is not dict or set(item)!=keys:raise ValueError('Exact ordinary-profile parity fields required')
        hashes=[program]+[item[k]for k in('primitive_bundle_sha256','reference_export_sha256','parity_receipt_sha256','actual_packet_receipt_sha256')]
        if any(type(v)is not str or len(v)!=64 or any(c not in'0123456789abcdef'for c in v)for v in hashes):raise ValueError('SHA256 ordinary-profile identities required')
        if (item['profile']!='ordinary' or item['task']not in('regression','binary','multiclass')or item['family']not in('boost','bag')
            or any(type(item[k])is not int or item[k]<=0 for k in('training_rows','features','members','scalar_trees'))
            or any(type(item[k])is not int or item[k]<0 for k in('numeric_features','nominal_features'))
            or item['numeric_features']+item['nominal_features']!=item['features']
            or item['isolated_retrain_parity']is not True or item['persistence_exact']is not True
            or type(item['qualification_scope'])is not str or not item['qualification_scope']):
            raise ValueError('Authentic scoped ordinary training evidence required')
    found=value['entries'].get(identity['program_sha256'])
    if found is None or found['primitive_bundle_sha256']!=identity['primitive_bundle_sha256']:return None
    if found['task']!=task or found['family']!=family:raise ValueError('Ordinary evidence task/family mismatch')
    return dict(found)


def exact_runtime_parity(root,description,identity,text):
    """Keep exact runtime portability separate from parameter-family evidence."""
    from .parametric_export import _contract_kind, _current_environment, _hash
    from .persistence import read_regular_bytes
    import platform

    try:
        value=json.loads(read_regular_bytes(root/'runtime_exact_training_qualification.json',65536))
    except FileNotFoundError:
        return None
    if (type(value)is not dict or set(value)!={'schema','entries'}
            or value['schema']!='P12_EXACT_RUNTIME_TRAINING_PARITY_1'
            or type(value['entries'])is not list or len(value['entries'])>64):
        raise ValueError('Bounded exact-runtime training certificates required')
    hashes=('program_sha256','family_sha256','primitive_bundle_sha256','executable_ast_sha256',
            'code_bytes_sha256','origin_receipt_sha256','isolated_receipt_sha256',
            'reference_source_sha256','weights_sha256','predictions_sha256')
    fields=set(hashes)|{'environment','contract_kind','training_rows','numeric_features',
                        'probe_rows','qualification_scope'}
    environment_fields={'platform','pointer_bits','python','numpy','backend','machine'}
    match=dict(identity,family_sha256=description['family_sha256'])
    candidates=[]
    seen=set()
    for row in value['entries']:
        if (type(row)is not dict or set(row)!=fields or any(not _hash(row[k])for k in hashes)
                or row['contract_kind']not in ('ordinary','frontier','typed','ordinary_capacity','frontier_capacity')
                or any(type(row[k])is not int or row[k]<1 for k in ('training_rows','numeric_features','probe_rows'))
                or type(row['qualification_scope'])is not str or not 0<len(row['qualification_scope'])<=4096):
            raise ValueError('Exact-runtime training certificate fields differ')
        env=row['environment']
        if type(env)is not dict:
            raise ValueError('Typed exact-runtime environment required')
        system=env.get('platform')
        expected_fields=environment_fields|({'libc'} if system=='linux' else set())
        if (system not in ('win32','linux') or set(env)!=expected_fields
                or any(type(env[k])is not str or not env[k] for k in ('python','numpy'))
                or (env['pointer_bits'],env['backend'],env['machine'])!=(64,'explicit Python','x86_64')):
            raise ValueError('Exact x86-64 Python environment required')
        libc=env.get('libc',[])
        if system=='linux' and (type(libc)is not list or len(libc)!=2 or libc[0]!='glibc'
                                or type(libc[1])is not str or not libc[1]):
            raise ValueError('Exact Linux glibc identity required')
        signature=(row['program_sha256'],row['family_sha256'],system,env['python'],env['numpy'],*libc)
        if signature in seen:
            raise ValueError('Duplicate exact-runtime training certificate')
        seen.add(signature)
        if row['contract_kind']==_contract_kind(description) and all(row[k]==v for k,v in match.items()):
            candidates.append(row)
    if not candidates or platform.machine().lower() not in ('amd64','x86_64'):
        return None
    current=dict(_current_environment(),machine='x86_64')
    if current['platform']=='linux':
        current['libc']=list(platform.libc_ver())
    selected=next((row for row in candidates if row['environment']==current),None)
    if selected is None:
        return None
    lines=text.splitlines(keepends=True)
    ordinary=[line for line in lines if not line.startswith('EXPORT_MANIFEST = ')]
    if len(ordinary)!=len(lines)-1:
        raise ValueError('Expected one inert manifest line in the exact trainer')
    code=hashlib.sha256(''.join(ordinary).encode('utf-8')).hexdigest()
    return dict(selected) if code==selected['code_bytes_sha256'] else None
