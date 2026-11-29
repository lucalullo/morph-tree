"""Portable staging must satisfy the existing strict publication payload gate."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('build_artifacts_review',ROOT/'tools/build_artifacts.py')
build=importlib.util.module_from_spec(spec);spec.loader.exec_module(build)

class PortableSdist(unittest.TestCase):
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
