"""Build from a verified isolated copy; never mutate reviewed sources."""
import argparse, importlib.util, json, os, shutil, subprocess, sys, tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def source_distribution_copy(work, files):
    """Stage the exact reviewed source bytes; never ship a compiled library.

    The source's native manifest records a prior binary identity; its binary
    is absent. The wheel hook compiles for the local target and refreshes its
    own copy. Regenerating source manifests here would violate the release
    gate, which compares every sdist member against the reviewed commit.
    """
    native_bin = 'python/morphtree/_native/bin/'
    if any(name.startswith(native_bin) for name in files):
        raise RuntimeError('Reviewed portable source must not include native binaries')
    source = work / 'sdist-source'
    source.mkdir()
    for name in (*files, 'SOURCE_MANIFEST.json'):
        target = source / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    spec = importlib.util.spec_from_file_location('sdist_inventory', source / 'tools/check_repository.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if module.check() != files:
        raise RuntimeError('Portable sdist source inventory differs from reviewed source')
    return source

def run_logged(command, cwd, env, log_path, timeout):
    """Keep the original failure and expose its diagnostics to the CI log."""
    print(f'Build command: {command!r}; cwd={cwd}', flush=True)
    try:
        with log_path.open('x', encoding='utf8') as log:
            result = subprocess.run(command, cwd=cwd, env=env, stdout=log,
                                    stderr=subprocess.STDOUT, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        if log_path.is_file():
            print(log_path.read_text(encoding='utf8', errors='replace'), flush=True)
        raise
    if result.returncode:
        print(log_path.read_text(encoding='utf8', errors='replace'), flush=True)
        raise RuntimeError(f'Build command failed once (exit {result.returncode}); log: {log_path}')


def build_command(kind, destination):
    """Use the pinned PEP 517 backend directly, without build's CLI parser."""
    if kind not in ('sdist', 'wheel'):
        raise ValueError('Unsupported distribution kind')
    code = ('import sys; from pathlib import Path; from hatchling import build; '
            'destination = Path(sys.argv[1]); destination.mkdir(parents=True, exist_ok=True); '
            f'print(build.build_{kind}(str(destination)))')
    return [sys.executable, '-I', '-B', '-c', code, str(destination)]


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--outdir',type=Path,default=ROOT/'dist')
    parser.add_argument('--log-dir', type=Path, help='Existing or new directory outside reviewed sources for retained build logs')
    parser.add_argument('--manylinux',action='store_true',help='Linux-only auditwheel repair, with unchanged package/library payload')
    args=parser.parse_args();out=args.outdir.resolve()
    if args.manylinux and not sys.platform.startswith('linux'):raise RuntimeError('--manylinux requires an actual Linux build environment')
    if out.exists() and any(out.iterdir()):raise RuntimeError('Output must be empty; preserve existing artifacts')
    spec=importlib.util.spec_from_file_location('source_inventory',ROOT/'tools/check_repository.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);files=module.check()
    work=Path(tempfile.mkdtemp(prefix='morphtree-source-build-'));source=work/'source';source.mkdir()
    logs = args.log_dir.resolve() if args.log_dir else work
    logs.mkdir(parents=True, exist_ok=True)
    for name in [*files,'SOURCE_MANIFEST.json']:
        target=source/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    out.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',VSCMD_SKIP_SENDTELEMETRY='1')
    portable = source_distribution_copy(work, files)
    for kind in ('sdist','wheel'):
        destination=work/'raw-wheel' if kind=='wheel' and args.manylinux else out
        run_logged(build_command(kind, destination),
                   portable if kind=='sdist' else source, env, logs/(kind+'.log'), 120)
    if args.manylinux:
        wheels=list((work/'raw-wheel').glob('*.whl'))
        if len(wheels)!=1:raise RuntimeError('Exactly one raw Linux wheel required')
        run_logged([sys.executable,'-I','-B',str(source/'tools/audit_linux_wheel.py'),
                    '--wheel',str(wheels[0]),'--outdir',str(out)],
                   source, env, logs/'audit.log', 150)
    module.check()
    print(json.dumps({'status':'BUILT_NOT_YET_INSTALLED_TESTED','artifacts':str(out),
                      'retained_build_logs':str(logs),'model_fits':0}))
if __name__=='__main__':main()
