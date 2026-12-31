"""Portable staging must satisfy the existing strict publication payload gate."""
import importlib.util
import hashlib
import contextlib
import io
import os
import sys
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('build_artifacts_review',ROOT/'tools/build_artifacts.py')
build=importlib.util.module_from_spec(spec);spec.loader.exec_module(build)
spec=importlib.util.spec_from_file_location('build_native_review',ROOT/'tools/build_native.py')
native=importlib.util.module_from_spec(spec);spec.loader.exec_module(native)

class PortableSdist(unittest.TestCase):
    def test_build_command_bypasses_frontend_parser(self):
        for kind in ('sdist', 'wheel'):
            command = build.build_command(kind, Path('output with spaces'))
            self.assertEqual(command[:4], [sys.executable, '-I', '-B', '-c'])
            self.assertIn('build.build_' + kind, command[4])
            self.assertEqual(command[5], 'output with spaces')
            compile(command[4], '<build command>', 'exec')
        with self.assertRaises(ValueError):
            build.build_command('editable', Path('output'))

    def test_failed_build_exposes_and_retains_output(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            log = root / 'failure.log'
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                with self.assertRaisesRegex(RuntimeError, 'exit 7'):
                    build.run_logged([sys.executable, '-c',
                                      "import sys; print('build diagnostic'); sys.exit(7)"],
                                     root, dict(os.environ), log, 30)
            self.assertIn('build diagnostic', log.read_text(encoding='utf8'))
            self.assertIn('build diagnostic', output.getvalue())

    def test_stage_retains_exact_reviewed_members(self):
        files=json.loads((ROOT/'SOURCE_MANIFEST.json').read_text('utf8'))['files']
        with tempfile.TemporaryDirectory() as d:
            staged=build.source_distribution_copy(Path(d),files)
            actual={p.relative_to(staged).as_posix() for p in staged.rglob('*') if p.is_file()}
            self.assertEqual(actual,set(files)|{'SOURCE_MANIFEST.json'})
            for name in actual:
                self.assertEqual((staged/name).read_bytes(),(ROOT/name).read_bytes(),name)

    def test_stage_rejects_precompiled_source(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(RuntimeError,'native binaries'):
                build.source_distribution_copy(Path(d),{'python/morphtree/_native/bin/win_amd64/morphtree_kernels.dll':'not-a-real-hash'})
            self.assertFalse((Path(d)/'sdist-source').exists())

    def test_prebuilt_checks_distinguish_rebuild_from_invalid_cache(self):
        source = ROOT/'python/morphtree/_native'
        original = (source/'manifest.json').read_bytes()
        reviewed = json.loads(original)
        payload = b'Offline build fixture'
        reviewed['binary_sha256'] = hashlib.sha256(payload).hexdigest()
        with tempfile.TemporaryDirectory() as name, patch.object(native, 'NATIVE', Path(name)):
            staging = Path(name)
            (staging/'__init__.py').write_bytes((source/'__init__.py').read_bytes())
            (staging/'src').mkdir()
            for path in reviewed['sources']:
                (staging/path).write_bytes((source/path).read_bytes())
            manifest = staging/'manifest.json'
            binary = staging/reviewed['library']
            binary.parent.mkdir(parents=True)
            target = reviewed['platform']
            self.assertFalse(native.prebuilt_matches(target))
            manifest.write_text(json.dumps(reviewed), encoding='utf8')
            self.assertFalse(native.prebuilt_matches(target))
            binary.write_bytes(payload)
            self.assertTrue(native.prebuilt_matches(target))
            opposite = 'linux_x86_64' if target == 'win_amd64' else 'win_amd64'
            self.assertFalse(native.prebuilt_matches(opposite))
            manifest.write_text(json.dumps({**reviewed, 'ABI': True}), encoding='utf8')
            with self.assertRaisesRegex(ValueError, 'capability mismatch'):
                native.prebuilt_matches(target)
            manifest.write_text(json.dumps(reviewed), encoding='utf8')
            binary.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'binary differs'):
                native.prebuilt_matches(target)
            binary.write_bytes(payload)
            (staging/'src/histogram.c').write_bytes(b'Changed owned source for a new build')
            self.assertFalse(native.prebuilt_matches(target))
