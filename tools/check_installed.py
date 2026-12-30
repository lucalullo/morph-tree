"""Portable zero-fit check of the installed package, outside the source tree."""
import hashlib,json,os,shutil,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.dont_write_bytecode=True
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import morphtree
PACKAGE=Path(morphtree.__file__).resolve().parent
if not PACKAGE.is_relative_to(Path(sys.prefix).resolve()) or PACKAGE.is_relative_to(ROOT):
    raise RuntimeError('MorphTree must be imported from the installed environment')
from morphtree.booster import BinaryHistogramBooster
from morphtree.tree import HistogramTree
from morphtree.scalable import verify_source_identity
from morphtree._native.loader import runtime_info

def inventory(root):
    return {p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob('*')) if p.is_file()}

def verify_ci_readme_description():
    """CI-only check: current checkout, without changing release approval."""
    import email.policy, importlib.metadata
    from email.parser import Parser
    raw = importlib.metadata.distribution('morphtree').read_text('METADATA')
    body = Parser(policy=email.policy.compat32).parsestr(raw).get_payload()
    actual = hashlib.sha256(body.replace('\r\n', '\n').encode('utf8')).hexdigest()
    expected = hashlib.sha256((ROOT / 'README.md').read_bytes().replace(b'\r\n', b'\n')).hexdigest()
    if actual != expected:
        raise AssertionError('Installed description differs from the current README.md')

def copy_test_sources(work, directories):
    sources = {}
    for directory in directories:
        for path in sorted(directory.glob('test_*.py')):
            if path.name in sources:
                raise RuntimeError(f'Duplicate test filename: {sources[path.name]} and {path}')
            sources[path.name] = path
    for name, source in sources.items():
        shutil.copyfile(source, work / name)

def replace_release_description_test(suite):
    """Swap only the release-approval assertion for an equivalent CI integrity check."""
    replaced = [0]
    def walk(group):
        result = unittest.TestSuite()
        for case in group:
            if isinstance(case, unittest.TestSuite):
                result.addTest(walk(case))
            elif case.id().endswith('PublicDescription.test_installed_description_matches_source_contract'):
                replaced[0] += 1
                result.addTest(unittest.FunctionTestCase(verify_ci_readme_description))
            else:
                result.addTest(case)
        return result
    updated = walk(suite)
    if replaced[0] != 1:
        raise AssertionError('Expected exactly one release-description assertion to replace')
    return updated

HISTOGRAM, HISTOGRAM_REASON = ('test_ordinary_growth_support.OrdinaryGrowthSupport.test_windows_ordered_binary_probe_preserves_all_histogram_lanes', 'Qualified CPython Windows x64 ordered histogram profile required')
LONG_PATH, PATH_REASON = ('test_prediction_arrays.PredictionArrays.test_cli_loads_long_local_feature_path', 'Windows path syntax')

SUITE_SHA256 = '2cfbd9bc2dd83dffb822a637e5274b088ea8bbbfa06df93bccf7b1df2cf14b3f'


def check_inventory(group):
    # Check before CI substitutes the single current-description assertion.
    def cases(suite):
        for case in suite:
            if isinstance(case, unittest.TestSuite):
                yield from cases(case)
            else:
                yield case.id()
    names = sorted(cases(group))
    digest = hashlib.sha256('\n'.join(names).encode('utf8')).hexdigest()
    if digest != SUITE_SHA256:
        raise RuntimeError('Installed test inventory changed')


def platform_result(result,expected):
    """Owner-approved C coverage. Unrecognized environments fail closed."""
    from importlib.metadata import version
    from sysconfig import get_platform
    if (sys.implementation.name != 'cpython' or sys.version_info[:2] not in
            ((3, 12), (3, 13), (3, 14), (3, 15)) or sys.maxsize != (1 << 63) - 1):
        raise RuntimeError('Unqualified Python profile')
    tag = get_platform()
    windows = (sys.platform, tag) == ('win32', 'win-amd64')
    linux = (sys.platform, tag) == ('linux', 'linux-x86_64')
    if not (windows or linux):
        raise RuntimeError('Unqualified installed platform')
    required = {}
    anchor = windows and sys.version_info[:3] == (3, 12, 10)
    if windows and sys.version_info[:2] == (3, 12) and not anchor:
        raise RuntimeError('Windows reference lane requires CPython 3.12.10')
    if anchor and version('numpy') != '2.5.4':
        raise RuntimeError('Windows reference lane requires NumPy 2.5.4')
    if not anchor:
        required[HISTOGRAM] = HISTOGRAM_REASON
    if linux:
        required[LONG_PATH] = PATH_REASON
    omissions = [(test.id(), why) for test, why in result.skipped]
    if (not result.wasSuccessful() or result.errors or result.failures or result.unexpectedSuccesses
            or result.expectedFailures or expected != 123 or result.testsRun != expected
            or len(omissions) != len(required) or dict(omissions) != required):
        raise RuntimeError('Unexpected installed coverage, skip, failure or inventory')
    return required

def main():
    flags = sys.argv[1:]
    applicable = '--platform-coverage' in flags
    ci_mode = '--ci-current-readme' in flags
    if len(flags) != len(set(flags)) or set(flags) - {'--ci-current-readme', '--platform-coverage'}:
        raise SystemExit('Usage: check_installed.py [--ci-current-readme] [--platform-coverage]')
    previous=Path.cwd()
    source_before=inventory(ROOT)
    with tempfile.TemporaryDirectory(prefix='morphtree-public-check-') as d:
        work=Path(d)
        copy_test_sources(work, (ROOT/'python/tests/product', ROOT/'tests'))
        sys.path.insert(0,str(work));os.chdir(work)
        work_before=inventory(work)
        counts=[]
        exclusions=[]
        try:
            with patch.object(BinaryHistogramBooster,'fit',side_effect=AssertionError('No learner fits allowed')),patch.object(HistogramTree,'fit',side_effect=AssertionError('No tree fits allowed')):
                verify_source_identity()
                for repetition in (1,2):
                    # unittest consumes suites; rediscover tests, retaining the
                    # same directory and loaded native runtime/cache.
                    suite=unittest.defaultTestLoader.discover(str(work))
                    if applicable:
                        check_inventory(suite)
                    if ci_mode:
                        suite=replace_release_description_test(suite)
                    expected=suite.countTestCases()
                    if expected < 36:
                        raise RuntimeError('Required test suite missing')
                    result=unittest.TextTestRunner(verbosity=2).run(suite)
                    if applicable:
                        exclusions.append(platform_result(result, expected))
                    elif not result.wasSuccessful() or result.testsRun != expected or result.skipped:
                        raise RuntimeError('Installed suite failed, skipped tests or ran an unexpected test count')
                    if inventory(work) != work_before:
                        raise RuntimeError('Tests wrote or changed working-directory files')
                    if inventory(ROOT) != source_before:
                        raise RuntimeError('Tests changed the source repository')
                    counts.append(result.testsRun)
                if counts[0] != counts[1]:
                    raise RuntimeError('Installed test count changed between runs')
                info=runtime_info()
            if any(Path(m.__file__).resolve().is_relative_to(ROOT) for n,m in tuple(sys.modules.items())
                   if n.startswith('morphtree') and getattr(m,'__file__',None)):
                raise RuntimeError('Installed test suite imported MorphTree from the source repository')
            if applicable:
                if len(exclusions) != 2 or exclusions[0] != exclusions[1]:
                    raise RuntimeError('Inconsistent platform coverage')
                print(json.dumps({'status':'APPLICABLE_ZERO_FIT_PASS_STRICT_GATE_HOLD' if exclusions[0] else 'STRICT_ZERO_FIT_PASS',
                                  'suite_sha256':SUITE_SHA256, 'strict_no_skips':not exclusions[0], 'excluded_per_pass':exclusions[0],
                                  'Python':sys.version, 'executions':sum(counts), 'model_fits':0,
                                  'applicable_executions':sum(counts)-sum(map(len,exclusions)),
                                  'passes':len(counts),'tests':expected,'native':info},sort_keys=True))
                return
            print(json.dumps({'status':'PASS_INSTALLED_ZERO_FIT','Python':sys.version,
                              'tests':expected,'passes':len(counts),'test_executions':sum(counts),
                              'same_directory_repeated':True,'working_files_unchanged':True,
                              'source_files_unchanged':True,'package':str(PACKAGE),'native':info,'model_fits':0}))
        finally:os.chdir(previous)
if __name__=='__main__':main()
