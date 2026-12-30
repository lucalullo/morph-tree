"""Validate the reviewed source inventory without importing MorphTree."""
import hashlib, json, os, stat
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
EXCLUDED = {'.git', '__pycache__', '.native-builds', 'dist', 'build', '.venv', 'env'}
PRIVATE_DIRECTORIES = {'private_codex', '.agents', '.codex'}


def inventory():
    result = {}
    for directory, dirs, files in os.walk(ROOT, followlinks=False):
        dirs[:] = sorted(name for name in dirs if name not in EXCLUDED)
        for name in dirs + files:
            if name.casefold() in PRIVATE_DIRECTORIES or name.casefold() == 'agents.md':
                relative = (Path(directory) / name).relative_to(ROOT).as_posix()
                raise ValueError(f'Private material in public source inventory: {relative}')
            info = (Path(directory) / name).lstat()
            if getattr(info, 'st_file_attributes', 0) & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0) or stat.S_ISLNK(info.st_mode):
                raise ValueError('Source inventory refuses links/reparse points')
        for name in sorted(files):
            p = Path(directory) / name
            relative = p.relative_to(ROOT).as_posix()
            if relative == 'SOURCE_MANIFEST.json' or p.suffix in ('.pyc', '.pyo'):
                continue
            result[relative] = hashlib.sha256(p.read_bytes()).hexdigest()
    return result
def check():
    expected = json.loads((ROOT/'SOURCE_MANIFEST.json').read_text('utf8'))['files']
    actual = inventory()
    if actual != expected:
        raise RuntimeError('Source inventory drift: '+str(sorted(set(actual)^set(expected)))+
                           '; changed='+str([k for k in actual.keys()&expected.keys() if actual[k]!=expected[k]]))
    required = ['LICENSE', 'pyproject.toml', 'hatch_build.py', 'tools/build_native.py',
                'python/morphtree/_native/src/histogram.c', 'python/morphtree/_native/src/traversal.c']
    missing = sorted(set(required) - actual.keys())
    if missing:
        raise RuntimeError('Required source files missing: ' + ', '.join(missing))
    print(json.dumps({'status':'PASS_SOURCE_INVENTORY', 'files':len(actual), 'model_fits':0}))
    return actual
if __name__ == '__main__': check()
