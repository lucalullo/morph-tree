"""Product routing for installed P12 certificates, without training or private inputs."""
import hashlib
import json
import struct
import sys
import tempfile
import unittest
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import morphtree
from morphtree.tree import TreeNode


class ParameterFamilyExport(unittest.TestCase):
    def test_installed_certificates_reach_public_export_in_the_declared_environment(self):
        package = Path(morphtree.__file__).parent
        registry = json.loads((package / "parametric_training_qualification.json").read_bytes())
        rows = registry["entries"].values()
        families = Counter(row["descriptor"].get("contract_kind", "ordinary")
                           for row in rows if "shared_study_sha256" in row)
        self.assertEqual(families, {"ordinary": 24, "frontier": 12, "typed": 5})
        self.assertEqual(sum("shared_study_sha256" not in row for row in rows), 3)
        exact = {key for branch in ("ordinary", "atomic", "frontier", "partition_frontier")
                 for key in json.loads((package / (branch + "_training_qualification.json"))
                                       .read_bytes())["entries"]}
        self.assertEqual(len(exact), 44)

        study = next(s for s in registry["studies"].values() if s["contract_kind"] == "ordinary")
        anchor = next(a for a in study["anchors"] if a["kind"] == "N_LOW"
                      and a["spec"]["task"] == "regression" and a["spec"]["family"] == "boost")
        self.assertNotIn(anchor["program_sha256"], exact)
        spec = anchor["spec"]
        genome = spec["genome"]
        genome_digest = hashlib.sha256(json.dumps(genome, sort_keys=True, separators=(",", ":"))
                                      .encode()).hexdigest()
        # A hand-built, constant one-leaf model tests dispatch only. The paired
        # retraining evidence is independently identified by the study.
        packet = {"task": "regression", "family": "boost", "genome": genome,
                  "params": spec["parameters"], "encoder": {"schema": "SCALABLE_TRAIN_ENCODER_1",
                  "names": None, "columns": [{"kind": "numeric"}]},
                  "members": [{"base_score": 1.0, "n_features": 1, "steps": [1.0],
                               "binner": {"max_bins": spec["parameters"]["max_bins"],
                                          "policy": genome["binning_policy"], "thresholds": [[]]},
                               "trees": [{"nodes": [asdict(TreeNode())]}]}]}
        snapshot = {"schema": "SCALABLE_PRIVATE_MODEL_1", "model": packet, "classes": [],
                    "report": {"effective_seed": spec["seed"], "events": [
                        {"event": "PROGRAM_FROZEN", "genome_sha256": genome_digest}]}}
        environment = {"platform": sys.platform, "pointer_bits": struct.calcsize("P") * 8,
                       "python": ".".join(map(str, sys.version_info[:3])),
                       "numpy": np.__version__, "backend": "explicit Python"}
        with tempfile.TemporaryDirectory() as directory, morphtree.python_backend_scope():
            source = Path(directory) / "routing-model.json"
            source.write_text(json.dumps(snapshot), encoding="utf-8")
            model = morphtree.load_model(source)
            destination = Path(directory) / "algorithm.py"
            if environment == study["environment"]:
                result = model.export_algorithm(destination)
                self.assertTrue(result.autonomous)
                self.assertEqual(result.sha256, hashlib.sha256(destination.read_bytes()).hexdigest())
            else:
                with self.assertRaisesRegex(ValueError, "executable or environment"):
                    model.export_algorithm(destination)
                self.assertFalse(destination.exists())
