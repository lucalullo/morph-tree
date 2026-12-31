"""Offline adversarial publishing tests: no tokens, upload, model fit or network."""
import ast, base64, copy, csv, hashlib, importlib.util, io, json, os, socket, sys, tarfile, tempfile, unittest, urllib.error, zipfile
from email.message import Message
from pathlib import Path
from unittest.mock import patch
import yaml

ROOT=Path(__file__).resolve().parents[2]
def load(name,path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f'Cannot load {name}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
gate=load('publication_gate_tests',ROOT/'tools/publish_reviewed.py')
producer=load('build_provenance_tests',ROOT/'tools/write_build_provenance.py')
COMMIT='a'*40

class Publishing(unittest.TestCase):
    def setUp(self):
        self.network=patch.object(socket.socket,'connect',side_effect=AssertionError('Tests cannot use network'));self.network.start()
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.run=dict(id=123,run_attempt=1,repository=dict(full_name=gate.REPOSITORY),head_repository=dict(full_name=gate.REPOSITORY),
            head_sha=COMMIT,head_branch='main',path='.github/workflows/test.yml',event='workflow_dispatch',status='completed',conclusion='success')
        self.jobs=[dict(name=n,status='completed',conclusion='success',head_sha=COMMIT) for n in sorted(gate.PROFILES)]
        self.artifacts=[dict(name=n,id=i+1,expired=False,size_in_bytes=100,workflow_run=dict(head_sha=COMMIT)) for i,n in enumerate(sorted(gate.ARTIFACTS))]
        self.environment=dict(name='testpypi',protection_rules=[dict(type='required_reviewers',reviewers=[dict(type='User')])])
    def tearDown(self):self.network.stop();self.temp.cleanup()
    def origin(self):return gate.validate_origin(self.run,self.jobs,self.artifacts,self.environment,COMMIT,123,1)
    def test_pending_distribution_blocks_publication(self):
        root=self.fixture()
        status=gate.read(root/'docs/RELEASE_STATUS.json')
        status.update(current_distribution_training_verified=False,
                      local_technical_status='QUALIFICATION_PENDING')
        (root/'docs/RELEASE_STATUS.json').write_text(json.dumps(status),encoding='utf8')
        with self.assertRaisesRegex(ValueError,'qualification mismatch'):
            gate.require_policy('testpypi',gate.VERSION,root)

    def test_preparation_requires_exact_intent_and_typed_flags(self):
        root = self.fixture()
        path = root / 'docs/RELEASE_STATUS.json'
        original = gate.read(path)
        gate.require_policy('testpypi', gate.VERSION, root)
        for key, wrong in [('version_approved', 'false'), ('current_distribution_training_verified', 1),
                           ('prepared', 'false'), ('environment', 'pypi'),
                           ('publication_approved_by_preparation', True), ('runtime_dispatch_confirmation', '')]:
            status = copy.deepcopy(original)
            (status if key in status else status['testpypi_workflow'])[key] = wrong
            path.write_text(json.dumps(status), encoding='utf8')
            with self.subTest(key=key), self.assertRaises(ValueError):
                gate.require_policy('testpypi', gate.VERSION, root)

    def test_success_origin(self):self.assertTrue(self.origin()['required_reviewers_verified'])
    def test_exact_distribution_and_diagnostic_roster(self):
        expected = {f'{prefix}-{system}-{version}'
                    for prefix in ('morphtree', 'build-logs')
                    for system in ('windows-latest', 'ubuntu-24.04')
                    for version in ('3.12', '3.13', '3.14', '3.15')}
        self.assertEqual(len(expected), 16)
        self.assertEqual({a['name'] for a in self.origin()['artifacts']}, expected)
        original = copy.deepcopy(self.artifacts)
        for name in sorted(expected):
            self.artifacts = [a for a in original if a['name'] != name]
            with self.subTest(missing=name), self.assertRaises(ValueError):self.origin()
        for change in ('extra', 'duplicate_name', 'duplicate_id', 'expired_log', 'wrong_log_commit'):
            self.artifacts = copy.deepcopy(original)
            log = next(a for a in self.artifacts if a['name'].startswith('build-logs-'))
            if change == 'extra':self.artifacts.append(dict(log, name='unexpected', id=999))
            elif change == 'duplicate_name':self.artifacts.append(dict(log, id=999))
            elif change == 'duplicate_id':self.artifacts[0]['id'] = self.artifacts[1]['id']
            elif change == 'expired_log':log['expired'] = True
            else:log['workflow_run']['head_sha'] = 'b'*40
            with self.subTest(change=change), self.assertRaises(ValueError):self.origin()
        self.artifacts = original
    def test_reject_wrong_run_source_or_attempt(self):
        for field,value in [('id',124),('run_attempt',2),('head_sha','b'*40),('head_branch','feature'),('path','.github/workflows/other.yml'),('event','pull_request'),('status','in_progress'),('conclusion','failure')]:
            old=self.run;self.run=copy.deepcopy(old);self.run[field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):self.origin()
            self.run=old
    def test_reject_fork_source(self):
        for key in ('repository','head_repository'):
            old=self.run[key];self.run[key]=dict(full_name='another/fork')
            with self.assertRaises(ValueError):self.origin()
            self.run[key]=old
    def test_reject_failed_skipped_missing_duplicate_jobs(self):
        for conclusion in ('skipped','cancelled','failure'):
            self.jobs[0]['conclusion']=conclusion
            with self.assertRaises(ValueError):self.origin()
        self.jobs[0]['conclusion']='success';self.jobs.pop()
        with self.assertRaises(ValueError):self.origin()
        self.jobs=[self.jobs[0]]*len(gate.PROFILES)
        with self.assertRaises(ValueError):self.origin()
    def test_reject_missing_expired_wrong_commit_artifacts(self):
        self.artifacts[0]['expired']=True
        with self.assertRaises(ValueError):self.origin()
        self.artifacts[0]['expired']=False;self.artifacts[0]['workflow_run']['head_sha']='b'*40
        with self.assertRaises(ValueError):self.origin()
        self.artifacts.pop()
        with self.assertRaises(ValueError):self.origin()
    def test_reject_missing_environment_reviewers(self):
        self.environment['protection_rules']=[]
        with self.assertRaises(ValueError):self.origin()
    def test_origin_api_responses_mocked(self):
        values=iter([self.run,dict(total_count=len(self.jobs),jobs=self.jobs),dict(total_count=len(self.artifacts),artifacts=self.artifacts),self.environment]);seen=[]
        def fetch(url,token):seen.append(url);return next(values)
        self.assertEqual(gate.inspect_origin(COMMIT,'123',1,'fake-test-token',fetch)['commit'],COMMIT)
        self.assertEqual(len(seen),4)
        self.assertTrue(all(v.startswith('https://api.github.com/repos/lucalullo/morph-tree/') for v in seen))
    def test_reject_incomplete_api_pagination(self):
        values=iter([self.run,dict(total_count=len(self.jobs)+1,jobs=self.jobs),dict(total_count=len(self.artifacts),artifacts=self.artifacts)])
        with self.assertRaises(ValueError):gate.inspect_origin(COMMIT,'123',1,'unused',lambda *args:next(values))
    def test_index_404_only(self):
        def absent(url):raise urllib.error.HTTPError(url,404,'Not Found',Message(),None)
        self.assertTrue(gate.require_version_absent(absent)['absent'])
        with self.assertRaises(ValueError):gate.require_version_absent(lambda url:{'info':{'version':'2.3.0'}})
        for code in (401,403,429,500):
            def failed(url,code=code):raise urllib.error.HTTPError(url,code,'Unavailable',Message(),None)
            with self.assertRaises(urllib.error.HTTPError):gate.require_version_absent(failed)
        with self.assertRaises(TimeoutError):gate.require_version_absent(lambda url:(_ for _ in ()).throw(TimeoutError()))
    def test_no_redirect_or_token_forwarding(self):
        with self.assertRaises(ValueError):gate.NoRedirect().redirect_request(None,None,None,None,None,None)
        with self.assertRaises(ValueError):gate.get_json('https://test.pypi.org/pypi/morphtree/2.3.0/json','fake')
        with self.assertRaises(ValueError):gate.get_json('https://example.invalid/')
    def fixture(self):
        root=self.root/'project';(root/'tools').mkdir(parents=True);(root/'docs').mkdir()
        (root/'README.md').write_bytes(b'# MorphTree\n\nExact approved description.\n')
        (root/'pyproject.toml').write_text(
            '[project]\nname="morphtree"\nversion="2.3.0"\nreadme={file="README.md",content-type="text/markdown"}\n'
            'requires-python=">=3.12,<3.16"\nlicense="MIT"\n'
            'dependencies=["optuna==5.0.0", "numpy>=1.26.0,<3"]\n'
            '[project.scripts]\nmorphtree="morphtree.cli:main"\n', encoding='utf8')
        (root/'tools/check_distribution.py').write_bytes((ROOT/'tools/check_distribution.py').read_bytes())
        manifest_path = root/'python/morphtree/_experimental/manifest.json'
        manifest_path.parent.mkdir(parents=True)
        package = manifest_path.parent.parent
        (package/'_native/src').mkdir(parents=True)
        contract = '_native/__init__.py'
        (package/contract).write_bytes((ROOT/'python/morphtree'/contract).read_bytes())
        (package/'_native/manifest.json').write_text('{}', encoding='utf8')
        for name in ('histogram', 'traversal'):
            (package/f'_native/src/{name}.c').write_text(f'/* {name} */\n', encoding='utf8')
        (package/'cli.py').write_text('def main():\n    pass\n', encoding='utf8')
        (root/'LICENSE').write_text('MIT license fixture\n', encoding='utf8')
        readme_sha = gate.sha(root/'README.md')
        manifest_path.write_text(json.dumps(dict(public_description=dict(
            README_sha256=readme_sha, normalized_description_sha256=readme_sha))), encoding='utf8')
        status=dict(version='2.3.0',version_approved=True,current_distribution_training_verified=True,local_technical_status='GO_SCOPED_LOCAL_DELIVERY',publication_approved=False,pypi_upload_enabled=False,testpypi_workflow=dict(
            prepared=True,environment='testpypi',runtime_dispatch_confirmation=gate.CONFIRMATION,
            publication_approved_by_preparation=False))
        (root/'docs/RELEASE_STATUS.json').write_text(json.dumps(status),encoding='utf8')
        source={p.relative_to(root).as_posix():gate.sha(p) for p in root.rglob('*') if p.is_file()}
        gate.publish(root/'SOURCE_MANIFEST.json',dict(files=source))
        return root
    def buildset(self,root,system,*,wheel_source_override=None,sdist_source_override=None,metadata_edit=None,
                 native_edit=None):
        folder=self.root/system;folder.mkdir()
        tag='win_amd64' if system=='Windows' else 'manylinux_2_17_x86_64'
        wheel=folder/('morphtree-2.3.0-py3-none-'+tag+'.whl')
        headers = (
            b"Metadata-Version: 2.4\nName: morphtree\nVersion: 2.3.0\n"
            b"Description-Content-Type: text/markdown\nLicense-Expression: MIT\n"
            b"License-File: LICENSE\n"
            b"Requires-Python: <3.16,>=3.12\nRequires-Dist: numpy<3,>=1.26.0\n"
            b"Requires-Dist: optuna==5.0.0\n"
        )
        if metadata_edit is not None:
            previous, replacement = metadata_edit
            if previous not in headers:
                raise ValueError(f"Unknown metadata fixture header: {previous!r}")
            headers = headers.replace(previous, replacement, 1)
        metadata = headers + b"\n" + (root/'README.md').read_bytes()
        package = root/'python/morphtree'
        payload = {p.relative_to(package).as_posix():p.read_bytes() for p in package.rglob('*') if p.is_file()}
        runtime = json.loads(payload.pop('_experimental/manifest.json'))
        if wheel_source_override is not None:
            payload['cli.py'] = wheel_source_override
        platform, library = (('win_amd64', 'bin/win_amd64/morphtree_kernels.dll') if system == 'Windows'
                             else ('linux_x86_64', 'bin/linux_x86_64/libmorphtree_kernels.so'))
        binary = b'Offline artifact fixture, never loaded.'
        payload['_native/'+library] = binary
        native_manifest = json.dumps(dict(ABI=1, schema='MORPHTREE_NATIVE_ABI_1',
            platform=platform, library=library, runtime_compilation=False, binary_sha256=hashlib.sha256(binary).hexdigest(),
            floating_point='binary64 ordered / strict', build_settings={},
            sources={f'src/{name}.c':hashlib.sha256(payload[f'_native/src/{name}.c']).hexdigest()
                     for name in ('histogram','traversal')})).encode()
        payload['_native/manifest.json'] = native_manifest if native_edit is None else native_edit(native_manifest)
        runtime.update(version='2.3.0', backend='automatic-native',
                       files={name:hashlib.sha256(data).hexdigest() for name,data in payload.items()})
        payload['_experimental/manifest.json'] = json.dumps(runtime).encode()
        members = {'morphtree/'+name:data for name,data in payload.items()}
        info = 'morphtree-2.3.0.dist-info/'
        members.update({info+'METADATA':metadata, info+'WHEEL':f'Root-Is-Purelib: false\nTag: py3-none-{tag}\n'.encode(),
                        info+'entry_points.txt':b'[console_scripts]\nmorphtree = morphtree.cli:main\n',
                        info+'licenses/LICENSE':(root/'LICENSE').read_bytes()})
        stream = io.StringIO(newline='')
        record = csv.writer(stream)
        for name,data in members.items():
            check = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip('=')
            record.writerow((name,'sha256='+check,len(data)))
        record.writerow((info+'RECORD','',''))
        members[info+'RECORD'] = stream.getvalue().encode()
        with zipfile.ZipFile(wheel,'w') as z:
            if system == 'Linux':
                z.writestr('morphtree/', b'')
                z.writestr(info, b'')
            for name,data in members.items():
                z.writestr(name,data)
        sdist=folder/'morphtree-2.3.0.tar.gz'
        with tarfile.open(sdist,'w:gz') as t:
            for p in sorted(root.rglob('*')):
                if p.is_file():
                    data = (sdist_source_override if p == root/'python/morphtree/cli.py' and sdist_source_override is not None
                            else p.read_bytes())
                    entry=tarfile.TarInfo('morphtree-2.3.0/'+p.relative_to(root).as_posix());entry.size=len(data);entry.mode=0o644 if system=='Windows' else 0o755;t.addfile(entry,io.BytesIO(data))
            entry=tarfile.TarInfo('morphtree-2.3.0/PKG-INFO');entry.size=len(metadata);t.addfile(entry,io.BytesIO(metadata))
        env=dict(GITHUB_SHA=COMMIT,GITHUB_EVENT_NAME='workflow_dispatch',GITHUB_REF='refs/heads/main',GITHUB_WORKFLOW_REF=gate.REPOSITORY+'/.github/workflows/test.yml@refs/heads/main',GITHUB_REPOSITORY=gate.REPOSITORY,GITHUB_RUN_ID='123',GITHUB_RUN_ATTEMPT='1',RUNNER_OS=system)
        env['RUNNER_TEMP']=str(folder.parent)
        coverage=producer.expected_coverage(system,'3.12',{p.name:dict(sha256=gate.sha(p)) for p in (wheel,sdist)})
        for kind,artifact in [('wheel',wheel),('sdist',sdist)]:
            path=folder.parent/f'morphtree-{kind}-coverage.json'
            path.write_text(json.dumps(coverage['installed_coverage'][artifact.name]),encoding='utf8')
        value=producer.manifest(env,[wheel,sdist],root,platform=system,python='3.12')
        gate.publish(folder/'BUILD_PROVENANCE.json',value)
        return folder,gate.sha(folder/'BUILD_PROVENANCE.json')
    def test_build_coverage_is_bound_to_both_artifacts_and_preserves_strict_status(self):
        root = self.fixture()
        for system in ('Windows', 'Linux'):
            folder, pin = self.buildset(root, system)
            path = folder / 'BUILD_PROVENANCE.json'
            original = gate.read(path)
            strict = system == 'Windows'
            expected = 'ALL_BUILD_AND_INSTALLED_CHECKS_PASSED' if strict else 'APPLICABLE_CHECKS_PASSED_STRICT_GATE_HOLD'
            self.assertEqual(original['validation'], expected)
            self.assertEqual(set(original['installed_coverage']), set(original['files']))
            for name, result in original['installed_coverage'].items():
                self.assertEqual(result['artifact_sha256'], original['files'][name]['sha256'])
                self.assertEqual(result['skipped'], [] if strict else [producer.HISTOGRAM, producer.LONG_PATH])
            gate.check_build_manifest(folder, pin, self.origin(), system, root)
            for key, bad in [('skipped', ['unapproved']), ('passes', 1), ('artifact_sha256', 'f'*64),
                             ('suite_sha256', 'e'*64), ('tests', 94), ('status', 'PASS')]:
                value = copy.deepcopy(original)
                value['installed_coverage'][next(iter(original['files']))][key] = bad
                path.write_text(json.dumps(value))
                with self.subTest(system=system, key=key), self.assertRaises(ValueError):
                    gate.check_build_manifest(folder, gate.sha(path), self.origin(), system, root)
            del original['installed_coverage']
            path.write_text(json.dumps(original))
            with self.assertRaises(ValueError):
                gate.check_build_manifest(folder, gate.sha(path), self.origin(), system, root)

    def test_producer_rejects_missing_or_misbound_coverage(self):
        root = self.fixture()
        folder, _ = self.buildset(root, 'Windows')
        env = dict(GITHUB_SHA=COMMIT, GITHUB_EVENT_NAME='workflow_dispatch', GITHUB_REF='refs/heads/main',
                   GITHUB_WORKFLOW_REF=gate.REPOSITORY+'/.github/workflows/test.yml@refs/heads/main',
                   GITHUB_REPOSITORY=gate.REPOSITORY, GITHUB_RUN_ID='123', GITHUB_RUN_ATTEMPT='1',
                   RUNNER_TEMP=str(folder.parent), RUNNER_OS='Windows')
        files = [*folder.glob('*.whl'), *folder.glob('*.tar.gz')]
        receipt = folder.parent / 'morphtree-sdist-coverage.json'
        receipt.unlink()
        with self.assertRaises(ValueError):
            producer.manifest(env, files, root, python='3.12')
        receipt.write_bytes((folder.parent/'morphtree-wheel-coverage.json').read_bytes())
        with self.assertRaises(ValueError):
            producer.manifest(env, files, root, python='3.12')
        with self.assertRaises(ValueError):
            producer.expected_coverage('Darwin', '3.12', {})

    def test_production_hard_block_even_with_global_go(self):
        root=self.fixture();gate.require_policy('testpypi','2.3.0',root)
        with self.assertRaises(ValueError):gate.require_policy('pypi','2.3.0',root)
        with self.assertRaises(ValueError):gate.require_policy('testpypi','3.0.0',root)
        self.assertFalse(gate.version_allowed('2.3.0','pypi'))
        with patch.object(sys,'argv',['publish_reviewed.py','--target','pypi']),self.assertRaisesRegex(SystemExit,'hard-blocked'):gate.main()
        with patch.object(sys,'argv',['publish_reviewed.py']),self.assertRaisesRegex(SystemExit,'verification-only'):gate.main()
    def test_valid_platform_sources_and_explicit_canonical_sdist(self):
        root=self.fixture();windows,wsha=self.buildset(root,'Windows');linux,lsha=self.buildset(root,'Linux')
        self.assertNotEqual(gate.sha(windows/'morphtree-2.3.0.tar.gz'),gate.sha(linux/'morphtree-2.3.0.tar.gz'))
        value=gate.prepare_bundle(windows,linux,wsha,lsha,self.origin(),self.root/'approved',root)
        self.assertEqual(len(value['files']),3)
        self.assertEqual(value['files']['morphtree-2.3.0.tar.gz'],gate.sha(windows/'morphtree-2.3.0.tar.gz'))
        with self.assertRaises(FileExistsError):gate.prepare_bundle(windows,linux,wsha,lsha,self.origin(),self.root/'approved',root)
    def test_reject_unapproved_manifest_artifact_and_extra_file(self):
        root=self.fixture();folder,pin=self.buildset(root,'Windows');origin=self.origin()
        with self.assertRaises(ValueError):gate.check_build_manifest(folder,'0'*64,origin,'Windows',root)
        wheel=next(folder.glob('*.whl'));raw=wheel.read_bytes();wheel.write_bytes(raw+b'changed')
        with self.assertRaises(ValueError):gate.check_build_manifest(folder,pin,origin,'Windows',root)
        wheel.write_bytes(raw);(folder/'extra.txt').write_text('x')
        with self.assertRaises(ValueError):gate.check_build_manifest(folder,pin,origin,'Windows',root)
    def test_reject_wrong_provenance_even_if_manifest_hash_reapproved(self):
        root=self.fixture();folder,pin=self.buildset(root,'Windows');path=folder/'BUILD_PROVENANCE.json';original=gate.read(path)
        for key,value in [('commit','b'*40),('build_run_attempt',2),('source_manifest_sha256','0'*64),('python','3.14'),('version','2.0.0')]:
            item=dict(original);item[key]=value;path.write_text(json.dumps(item))
            with self.subTest(key=key),self.assertRaises(ValueError):gate.check_build_manifest(folder,gate.sha(path),self.origin(),'Windows',root)
    def test_reject_source_tar_traversal_and_duplicate(self):
        for kind in ('traversal','duplicate'):
            path=self.root/(kind+'.tar.gz')
            with tarfile.open(path,'w:gz') as t:
                for name in (['../outside'] if kind=='traversal' else ['same','same']):
                    item=tarfile.TarInfo(name);item.size=1;t.addfile(item,io.BytesIO(b'x'))
            with self.assertRaises(ValueError):gate.sdist_payload(path)
    def test_reject_wheel_traversal_duplicate_and_links(self):
        for kind in ('traversal','duplicate','link'):
            path=self.root/(kind+'.whl')
            with zipfile.ZipFile(path,'w') as archive:
                if kind=='link':
                    entry=zipfile.ZipInfo('link');entry.create_system=3;entry.external_attr=0o120777<<16;archive.writestr(entry,'outside')
                else:
                    for name in (['../outside'] if kind=='traversal' else ['same','same']):archive.writestr(name,b'x')
            with self.assertRaises(ValueError):gate.safe_wheel(path)
    def test_reject_changed_source_payload(self):
        root=self.fixture();windows,wsha=self.buildset(root,'Windows');linux,lsha=self.buildset(root,'Linux')
        (root/'README.md').write_bytes(b'changed')
        with self.assertRaises(ValueError):gate.prepare_bundle(windows,linux,wsha,lsha,self.origin(),self.root/'bad',root)
    def test_artifact_check_rejects_source_drift_with_unchanged_description(self):
        root = self.fixture()
        windows, _ = self.buildset(root, 'Windows', wheel_source_override=b'# different wheel source\n')
        linux, _ = self.buildset(root, 'Linux', sdist_source_override=b'# different sdist source\n')
        distributions = load('distribution_fixture', root/'tools/check_distribution.py')
        with self.assertRaisesRegex(ValueError, 'Wheel source bytes differ for cli.py'):
            distributions.check_artifact(next(windows.glob('*.whl')))
        with self.assertRaisesRegex(ValueError, 'Source archive bytes differ'):
            distributions.check_artifact(next(linux.glob('*.tar.gz')))

    def test_artifacts_reject_private_paths_even_when_manifest_lists_them(self):
        test_root = self.root
        cases = (
            ('AGENTS.md', ('.tar.gz',)),
            ('python/morphtree/.CoDeX/note.txt', ('.whl', '.tar.gz')),
        )
        for index, (relative, suffixes) in enumerate(cases):
            self.root = test_root/str(index)
            root = self.fixture()
            private = root/relative
            private.parent.mkdir(parents=True, exist_ok=True)
            private.write_text('Private fixture', encoding='utf8')
            manifest_path = root/'SOURCE_MANIFEST.json'
            manifest = gate.read(manifest_path)
            manifest['files'][relative] = gate.sha(private)
            manifest_path.write_text(json.dumps(manifest), encoding='utf8')
            folder, _ = self.buildset(root, 'Windows')
            distributions = load('distribution_fixture', root/'tools/check_distribution.py')
            for suffix in suffixes:
                with self.subTest(relative=relative, artifact=suffix):
                    with self.assertRaisesRegex(ValueError, 'Private material in distribution'):
                        distributions.check_artifact(next(folder.glob('*'+suffix)))

    def test_artifact_member_names_are_portable_on_windows(self):
        distributions = load('distribution_fixture', ROOT/'tools/check_distribution.py')
        invalid = ('.', 'pkg/AUX.py', 'pkg/COM¹.txt', 'pkg/NUL .json',
                   'pkg/data.', 'pkg/data ', 'pkg/*', 'pkg/control\x01.json')
        for name in invalid:
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'Nonportable archive member'):
                distributions.portable_name(name)
        self.assertEqual(distributions.portable_name('pkg/Compressor.py'), 'pkg/compressor.py')

    def test_sdist_inventory_rejects_path_prefix_collisions(self):
        distributions = load('distribution_fixture', ROOT/'tools/check_distribution.py')
        cases = (('pkg/docs/a.md', 'pkg/Docs/b.md'),
                 ('pkg/docs', 'pkg/docs/b.md'),
                 ('pkg/docs', 'pkg/Docs/b.md'))
        for names in cases:
            with self.subTest(names=names), self.assertRaisesRegex(ValueError, 'Archive path has a case or file/directory collision'):
                distributions.validate_sdist_payload([], 'morphtree-2.3.0/', dict.fromkeys(names, 'a'*64), b'{}')
        distributions.validate_portable_inventory(('pkg/docs/a.md', 'pkg/docs/b.md'))
        distributions.validate_portable_inventory(('pkg/Straße/a.md', 'pkg/Strasse/b.md'))
        if os.name == 'nt':
            with self.assertRaisesRegex(ValueError, 'Archive path has a case or file/directory collision'):
                distributions.validate_portable_inventory(('pkg/é/a.md', 'pkg/É/b.md'))

    def test_artifact_validation_and_digest_share_one_open_file(self):
        import builtins

        root = self.fixture()
        folder, _ = self.buildset(root, 'Windows')
        distributions = load('distribution_fixture', root/'tools/check_distribution.py')
        for path in sorted(folder.glob('morphtree-*')):
            opened = []

            def observe(opener, path=path, opened=opened):
                def tracked(file, *args, **kwargs):
                    if isinstance(file, (str, os.PathLike)) and Path(file) == path:
                        opened.append(file)
                    return opener(file, *args, **kwargs)
                return tracked

            with self.subTest(path=path.name):
                with patch.object(io, 'open', observe(io.open)), patch.object(builtins, 'open', observe(builtins.open)):
                    checked = distributions.check_artifact(path)
                self.assertEqual(len(opened), 1)
                self.assertEqual(checked['artifact_sha256'], hashlib.sha256(path.read_bytes()).hexdigest())

    def test_artifacts_reject_unreviewed_installation_metadata(self):
        cases = (
            (b"Requires-Python: <3.16,>=3.12\n", b"Requires-Python: >=3.99\n", "Requires-Python"),
            (b"Requires-Python: <3.16,>=3.12\n",
             b"Requires-Python: <3.16,>=3.12\nRequires-Python: >=3.99\n", "Requires-Python"),
            (b"Requires-Dist: optuna==5.0.0\n", b"", "Requires-Dist"),
            (b"Requires-Dist: optuna==5.0.0\n",
             b"Requires-Dist: optuna==5.0.0\nRequires-Dist: unexpected>=1\n", "Requires-Dist"),
            (b"License-Expression: MIT\n", b"License-Expression: GPL-3.0-only\n", "License metadata"),
            (b"License-Expression: MIT\n", b"License-Expression: MIT\nLicense: other\n", "License metadata"),
            (b"License-File: LICENSE\n", b"", "License-File"),
            (b"License-File: LICENSE\n", b"License-File: NOTICE\n", "License-File"),
            (b"License-File: LICENSE\n", b"License-File: LICENSE\nLicense-File: LICENSE\n", "License-File"),
            (b"License-File: LICENSE\n", b"License-File: LICENSE\nDynamic: License-File\n", "must be static"),
            (b"License-Expression: MIT\n", b"License-Expression: MIT\nProvides-Extra: surprise\n", "Provides-Extra"),
            (b"Requires-Dist: optuna==5.0.0\n",
             b"Requires-Dist: optuna==5.0.0\nDynamic: Requires-Dist\n", "must be static"),
        )
        test_root = self.root
        for index, (previous, replacement, expected) in enumerate(cases):
            self.root = test_root/str(index)
            root = self.fixture()
            folder, _ = self.buildset(root, 'Windows', metadata_edit=(previous, replacement))
            distributions = load('distribution_fixture', root/'tools/check_distribution.py')
            for path in sorted(folder.glob('morphtree-*')):
                with self.subTest(path=path.name, replacement=replacement):
                    with self.assertRaisesRegex(ValueError, expected):
                        distributions.check_artifact(path)

    def test_wheel_native_metadata_must_also_pass_runtime_contract(self):
        cases = {
            'wrong ABI type': (lambda raw: json.dumps({**json.loads(raw), 'ABI': True}).encode(),
                               'capability mismatch'),
            'duplicate key': (lambda raw: b'{"ABI": 1,' + raw[1:], 'Duplicate native manifest key'),
            'nonfinite number': (lambda raw: raw.replace(b'"build_settings": {}', b'"build_settings":{"example": 1e999}'),
                                 'Nonfinite native manifest value'),
            'unbounded metadata': (lambda raw: raw + b' ' * (64 * 1024), 'exceeds its byte limit'),
        }
        directory = self.root
        for i, (name, (transform, error)) in enumerate(cases.items()):
            with self.subTest(case=name):
                self.root = directory/str(i)
                root = self.fixture()
                folder, _ = self.buildset(root, 'Windows', native_edit=transform)
                distributions = load('distribution_fixture', root/'tools/check_distribution.py')
                with self.assertRaisesRegex(ValueError, error):
                    distributions.check_artifact(next(folder.glob('*.whl')))

    def test_ci_producer_rejects_other_event_branch_and_duplicates(self):
        root=self.fixture();folder,pin=self.buildset(root,'Windows');files=[*folder.glob('*.whl'),*folder.glob('*.tar.gz')]
        env=dict(GITHUB_SHA=COMMIT,GITHUB_EVENT_NAME='push',GITHUB_REF='refs/heads/main',GITHUB_WORKFLOW_REF=gate.REPOSITORY+'/.github/workflows/test.yml@refs/heads/main',GITHUB_REPOSITORY=gate.REPOSITORY,GITHUB_RUN_ID='123',GITHUB_RUN_ATTEMPT='1',RUNNER_OS='Windows')
        with self.assertRaises(ValueError):producer.manifest(env,files,root)
        env['GITHUB_EVENT_NAME']='workflow_dispatch';env['GITHUB_REF']='refs/heads/other'
        with self.assertRaises(ValueError):producer.manifest(env,files,root)
        env['GITHUB_REF']='refs/heads/main'
        with self.assertRaises(ValueError):producer.manifest(env,[*files,files[0]],root)

class Workflow(unittest.TestCase):
    def test_exact_isolated_upload_guard_accepts_only_reviewed_test_bundle(self):
        workflow=yaml.load((ROOT/'.github/workflows/publish.yml').read_text('utf8'),Loader=yaml.BaseLoader)
        code=workflow['jobs']['publish-testpypi']['steps'][-2]['run']
        with tempfile.TemporaryDirectory() as temporary:
            folder=Path(temporary);packages=folder/'reviewed/packages';packages.mkdir(parents=True)
            names=['morphtree-2.3.0-py3-none-win_amd64.whl','morphtree-2.3.0-py3-none-manylinux_2_17_x86_64.whl','morphtree-2.3.0.tar.gz']
            for name in names:(packages/name).write_bytes(name.encode())
            receipt=dict(schema='MORPHTREE_TESTPYPI_APPROVAL_1',repository=gate.REPOSITORY,commit=COMMIT,build_run_id=123,build_run_attempt=1,target='testpypi',version='2.3.0',repository_url=gate.TESTPYPI,files={name:gate.sha(packages/name) for name in names})
            path=folder/'reviewed/APPROVED.json';path.write_text(json.dumps(receipt),encoding='utf8')
            env=dict(REQUESTED='true',APPROVAL=gate.CONFIRMATION,APPROVED_MANIFEST_SHA256=gate.sha(path),GITHUB_REPOSITORY=gate.REPOSITORY,GITHUB_SHA=COMMIT,REVIEWED_COMMIT=COMMIT,REVIEWED_RUN='123',REVIEWED_ATTEMPT='1')
            def execute(updates=None,error=404):
                class Opener:
                    def open(self,*args,**kwargs):
                        if error is None:return io.BytesIO(b'{}')
                        raise urllib.error.HTTPError('https://test.pypi.org/',error,'fixture',Message(),None)
                previous=os.getcwd()
                try:
                    os.chdir(folder)
                    with patch.dict(os.environ,{**env,**(updates or {})}),patch('urllib.request.build_opener',return_value=Opener()):exec(compile(code,'exact-publish.yml-guard','exec'),{})
                finally:os.chdir(previous)
            execute()
            for updates in ({'REQUESTED':'false'},{'APPROVAL':''},{'APPROVED_MANIFEST_SHA256':'0'*64},{'GITHUB_SHA':'b'*40},{'REVIEWED_ATTEMPT':'2'}):
                with self.subTest(updates=updates),self.assertRaises(RuntimeError):execute(updates)
            for error in (None,403,429,500):
                with self.subTest(index=error),self.assertRaises(RuntimeError):execute(error=error)
            (packages/names[0]).write_bytes(b'changed')
            with self.assertRaisesRegex(RuntimeError,'hash mismatch'):execute()
            (packages/names[0]).write_bytes(names[0].encode())
            (packages/'extra').write_bytes(b'x')
            with self.assertRaisesRegex(RuntimeError,'membership'):execute()
            (packages/'extra').unlink()
            receipt['repository_url']='https://upload.pypi.org/legacy/';path.write_text(json.dumps(receipt));env['APPROVED_MANIFEST_SHA256']=gate.sha(path)
            with self.assertRaisesRegex(RuntimeError,'PyPI is blocked'):execute()
    def test_oidc_job_is_test_only_isolated_and_manual(self):
        workflow=yaml.load((ROOT/'.github/workflows/publish.yml').read_text('utf8'),Loader=yaml.BaseLoader)
        self.assertEqual(set(workflow['on']),{'workflow_dispatch'})
        inputs=workflow['on']['workflow_dispatch']['inputs']
        self.assertNotIn('target',inputs);self.assertEqual(inputs['publish_testpypi']['default'],'false')
        self.assertNotIn('id-token',workflow['permissions'])
        pre=workflow['jobs']['preflight'];upload=workflow['jobs']['publish-testpypi']
        self.assertNotIn('id-token',pre['permissions']);self.assertEqual(upload['permissions']['id-token'],'write')
        self.assertEqual(upload['environment']['name'],'testpypi');self.assertEqual(upload['needs'],'preflight')
        uses=[step['uses'] for step in upload['steps'] if 'uses' in step]
        self.assertFalse(any('checkout' in s or 'setup-python' in s for s in uses))
        action=upload['steps'][-1];self.assertEqual(action['uses'],'pypa/gh-action-pypi-publish@release/v1')
        self.assertEqual(action['with']['repository-url'],gate.TESTPYPI)
        self.assertEqual(action['with']['skip-existing'],'false');self.assertEqual(action['with']['attestations'],'true')
        self.assertNotIn('password',action['with'])
        for job in workflow['jobs'].values():
            for step in job['steps']:
                if step.get('shell')=='python':ast.parse(step['run'])
        text=(ROOT/'.github/workflows/publish.yml').read_text('utf8')
        self.assertNotIn('secrets.',text);self.assertNotIn('twine upload',text)
        publishing=(ROOT/'release/PUBLISHING.md').read_text('utf8')
        self.assertIn('RELEASE_CHECKLIST.md',publishing)
        status=gate.read(ROOT/'docs/RELEASE_STATUS.json')
        self.assertFalse(status['pypi_upload_enabled'])
        self.assertFalse(status['publication_approved'])
    def test_provenance_emitted_after_metadata_and_tests(self):
        workflow=yaml.load((ROOT/'.github/workflows/test.yml').read_text('utf8'),Loader=yaml.BaseLoader)
        job=workflow['jobs']['scoped-zero-fit'];self.assertEqual(job['name'],'zero-fit-${{ matrix.os }}-${{ matrix.python }}')
        steps=job['steps'];position=next(i for i,s in enumerate(steps) if 'write_build_provenance.py' in s.get('run',''))
        self.assertTrue(any('unittest discover -s tools/tests' in s.get('run','') for s in steps[:position]))
        self.assertTrue(any('twine' in s.get('run','') and '--strict' in s['run'] for s in steps[:position]))
        self.assertIn('upload-artifact',steps[position+1]['uses'])

if __name__=='__main__':unittest.main()
