"""CI-only artifact manifest; emit after build, installed tests and Twine pass."""
import argparse, hashlib, json, os, re, sys, tomllib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

SUITE_SHA256 = '2cfbd9bc2dd83dffb822a637e5274b088ea8bbbfa06df93bccf7b1df2cf14b3f'
HISTOGRAM = 'test_ordinary_growth_support.OrdinaryGrowthSupport.test_windows_ordered_binary_probe_preserves_all_histogram_lanes'
LONG_PATH = 'test_prediction_arrays.PredictionArrays.test_cli_loads_long_local_feature_path'

def expected_coverage(system, python, files):
    """Same policy for CI and offline review. Only the installed checker can establish a pass."""
    if system not in ('Windows', 'Linux') or python not in ('3.12', '3.13', '3.14', '3.15'):
        raise ValueError('Unqualified build profile')
    skipped = []
    if (system, python) != ('Windows', '3.12'):
        skipped.append(HISTOGRAM)
    if system == 'Linux':
        skipped.append(LONG_PATH)
    validation = ('APPLICABLE_CHECKS_PASSED_STRICT_GATE_HOLD' if skipped
                  else 'ALL_BUILD_AND_INSTALLED_CHECKS_PASSED')
    status = 'APPLICABLE_ZERO_FIT_PASS_STRICT_GATE_HOLD' if skipped else 'STRICT_ZERO_FIT_PASS'
    coverage = {name: dict(status=status, tests=123, passes=2, skipped=sorted(skipped),
                           suite_sha256=SUITE_SHA256, artifact_sha256=info['sha256'])
                for name, info in files.items()}
    return dict(validation=validation, installed_coverage=coverage)

def manifest(env,files,root=ROOT,platform=None,python=None):
    if not re.fullmatch('[0-9a-f]{40}',env['GITHUB_SHA']) or env['GITHUB_EVENT_NAME']!='workflow_dispatch':raise ValueError('Explicit CI commit required')
    if env['GITHUB_REF']!='refs/heads/main':raise ValueError('Main branch build required')
    if env['GITHUB_WORKFLOW_REF']!=env['GITHUB_REPOSITORY']+'/.github/workflows/test.yml@refs/heads/main':raise ValueError('Qualified build workflow required')
    if len(files)!=2 or sum(p.name.endswith('.whl') for p in files)!=1 or sum(p.name.endswith('.tar.gz') for p in files)!=1:raise ValueError('One wheel and one sdist required')
    platform = platform or env['RUNNER_OS']
    python = python or '.'.join(map(str, sys.version_info[:2]))
    artifacts = {p.name:dict(sha256=sha(p),size=p.stat().st_size) for p in sorted(files)}
    checked = expected_coverage(platform, python, artifacts)
    for name, expected in checked['installed_coverage'].items():
        kind = 'wheel' if name.endswith('.whl') else 'sdist'
        path = Path(env['RUNNER_TEMP']) / f'morphtree-{kind}-coverage.json'
        if path.is_symlink() or not path.is_file() or json.loads(path.read_bytes()) != expected:
            raise ValueError(f'Missing or inconsistent installed coverage for {kind}')
    return dict(schema='MORPHTREE_BUILD_PROVENANCE_2',repository=env['GITHUB_REPOSITORY'],commit=env['GITHUB_SHA'],
        build_run_id=int(env['GITHUB_RUN_ID']),build_run_attempt=int(env['GITHUB_RUN_ATTEMPT']),workflow='.github/workflows/test.yml',
        event=env['GITHUB_EVENT_NAME'],ref=env['GITHUB_REF'],platform=platform,python=python,
        version=tomllib.loads((root/'pyproject.toml').read_text('utf8'))['project']['version'],source_manifest_sha256=sha(root/'SOURCE_MANIFEST.json'),
        README_sha256=sha(root/'README.md'),files=artifacts,**checked)
def main():
    p=argparse.ArgumentParser();p.add_argument('--dist',type=Path,default=ROOT/'dist');a=p.parse_args()
    value=manifest(os.environ,sorted(a.dist.glob('*.whl'))+sorted(a.dist.glob('*.tar.gz')))
    with (a.dist/'BUILD_PROVENANCE.json').open('x',encoding='utf8') as f:json.dump(value,f,indent=2,sort_keys=True);f.write('\n')
    print(json.dumps(value,sort_keys=True))
if __name__=='__main__':main()
