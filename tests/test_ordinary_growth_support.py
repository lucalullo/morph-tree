"""Zero-fit checks for the exact support-equivalence and receipt domain."""

from dataclasses import asdict
from copy import deepcopy
import unittest
import sys

from morphtree.backend import PythonBackend
from morphtree.config import AlgorithmGenome, HyperParams
from morphtree.growth_support import KIND, SCHEMA, feasible_proof, support_proof, validate_lineage, values
from morphtree.operation_limits import OperationReservationExceeded
from morphtree.product_quality import MutationHistory
from morphtree.scalable_backend import ScalableBackend
from morphtree.scalable_receipts import Ledger, MAX_OPERATION_EVENTS, _validate_event_order, sha


class OrdinaryGrowthSupport(unittest.TestCase):
    def setUp(self):
        self.parent = AlgorithmGenome()
        self.child = self.parent.mutate(growth_policy='depthwise')
        self.params = HyperParams(n_estimators=1, min_samples_leaf=20, row_fraction=1.)
        self.backend = ScalableBackend()

    def test_windows_ordered_binary_probe_preserves_all_histogram_lanes(self):
        from array import array
        from importlib.metadata import PackageNotFoundError, version
        from sysconfig import get_platform
        from morphtree.family_contracts import _automatic_probe
        from morphtree.scalable_backend import Column
        from morphtree.scalable_data import Resources
        from morphtree.tree import HistogramTree

        if (sys.platform != 'win32' or sys.implementation.name != 'cpython'
                or sys.version_info[:3] != (3, 12, 10) or get_platform() != 'win-amd64'
                or sys.maxsize != (1 << 63) - 1):
            self.skipTest('Qualified CPython Windows x64 ordered histogram profile required')
        try:
            if version('numpy') != '2.5.4':
                self.skipTest('Qualified NumPy profile required')
        except PackageNotFoundError:
            self.skipTest('Qualified NumPy profile required')

        rows = list(range(1024))
        features, sizes = (0, 1, 2, 3), (3, 3, 3, 3)
        columns = [Column('B', ((i + f) % 3 for i in rows)) for f in features]
        resource = Resources(64 * 1024**2, 20)
        probe, reserve = _automatic_probe('binary', self.parent, self.params, self.backend,
                                          columns, rows, features, sizes, resource)
        reserve(100_000, 'Synthetic histogram workspace')
        self.assertTrue(probe.ordered_children)
        scalar = HistogramTree(self.parent, self.params, self.backend)
        gradient = array('d', ((i % 4 - 1.5) / 2 for i in rows))
        hessian = array('d', ((i % 7 + 1) / 9 for i in rows))
        residual = array('d', (-g for g in gradient))
        zero = array('d', [0.]) * len(rows)
        for selected in (rows, list(reversed(rows)), [i // 2 for i in rows]):
            expected = scalar._histograms(columns, selected, gradient, hessian, residual, zero, features, sizes)
            actual = probe._histograms(columns, selected, gradient, hessian, residual, zero, features, sizes)
            self.assertEqual([[lane.tobytes() for lane in expected[f]] for f in features],
                             [[lane.tobytes() for lane in actual[f]] for f in features])
        self.assertEqual(probe.histogram_builds, scalar.histogram_builds)

        nominal = [Column('I', columns[0], True), *columns[1:]]
        fallback, _ = _automatic_probe('binary', self.parent, self.params, self.backend,
                                      nominal, rows, features, sizes, resource)
        self.assertIs(type(fallback), HistogramTree)
        small = Resources(100_000, 20)
        fallback, reserve = _automatic_probe('binary', self.parent, self.params, self.backend,
                                            columns, rows, features, sizes, small)
        reserve(1, 'Insufficient ordered scratch')
        self.assertFalse(fallback.ordered_children)

    def test_strict_row_support_and_program_domain(self):
        def proof(parent=self.parent, child=self.child, params=self.params, **kwargs):
            scope = dict(family='boost', fitted_rows=79, backend=self.backend)
            scope.update(kwargs)
            return support_proof(parent, child, params, **scope)

        self.assertEqual(proof()['tree_occurrences'], 79)
        self.assertEqual(proof()['strict_limit'], 80)
        self.assertIsNone(proof(fitted_rows=80))
        self.assertIsNone(proof(fitted_rows=True))
        self.assertIsNone(proof(family='bag'))
        self.assertIsNone(proof(backend=PythonBackend()))
        self.assertIsNone(proof(params=HyperParams(n_estimators=2, min_samples_leaf=20)))
        changed = self.parent.mutate(missing_policy='left')
        self.assertIsNone(proof(parent=changed, child=changed.mutate(growth_policy='depthwise')))
        self.assertIsNone(proof(child=self.child.mutate(missing_policy='left')))

    def test_nomination_scope(self):
        scope = dict(family='boost', train_rows=72, backend=self.backend, automatic_time=False,
                     automatic_receipt_domain=False, external_observer=False, reuse=False,
                     experimental=False, one_lineage=True, near_physical_limit=False, generation=0)
        self.assertIsNotNone(feasible_proof(self.parent, self.child, self.params, **scope))
        for key in ('automatic_time', 'automatic_receipt_domain', 'external_observer', 'reuse',
                    'experimental', 'one_lineage', 'near_physical_limit'):
            with self.subTest(key=key):
                self.assertIsNone(feasible_proof(self.parent, self.child, self.params,
                                                 **dict(scope, **{key: not scope[key]})))
        self.assertIsNone(feasible_proof(self.parent, self.child, self.params,
                                         **dict(scope, generation=1)))

    def test_proof_receipt_and_debt(self):
        fields = dict(proof_schema=SCHEMA, generation=0, operator='growth_policy', decision='ROLLBACK',
                      parent_model_sha256='1'*64, proposed_program=self.child.to_dict(),
                      parent_program=self.parent.to_dict(), parameters=asdict(self.params), SEARCH_risk=.5,
                      parent_prediction_sha256='2'*64, diagnosis_sha256='3'*64, TRAIN_rows=72,
                      tree_occurrences=72, reason='ROW_SUPPORT_PREVENTS_COMPETING_ORDINARY_SPLITS',
                      backend='ScalableBackend', logical_attempts=1, native_components=0, scalar_trees=0)
        values(KIND, fields)
        with self.assertRaises(ValueError):
            values(KIND, dict(fields, tree_occurrences=73))
        with self.assertRaises(ValueError):
            values(KIND, dict(fields, native_components=1))
        with self.assertRaises(ValueError):
            values(KIND, dict(fields, SEARCH_risk=-.1))
        ledger = Ledger()
        ledger.sequence = MAX_OPERATION_EVENTS - 4
        ledger.ensure_capacity(4, finalizing=True)
        event = ledger.emit(KIND, fields)
        ledger.logical_extra += 3
        with self.assertRaises(OperationReservationExceeded):
            ledger.ensure_capacity(1, finalizing=True)
        _validate_event_order([event], False)
        with self.assertRaises(ValueError):
            _validate_event_order([event, event], False)
        history = MutationHistory([event])
        self.assertIn('Equivalent by row support', history._repr_html_())

    def test_proof_retains_exact_screening_winner_and_risk(self):
        # A helper-level interrupted lineage: no learned state or full fit claim.
        program, parameters = self.parent.to_dict(), asdict(self.params)
        screen_start = dict(event='NATIVE_FIT_STARTED', phase='SCREEN', family='boost', role='TRAIN',
                            rows=72, source_rows=72, reserved_scalar_trees=1,
                            params_sha256=sha(parameters), program_sha256=sha(program))
        losses = dict(boost=.25, bag=.5)
        events = [screen_start, dict(screen_start, family='bag'),
                  dict(event='SCREEN_COMPLETED', losses=losses, parent='boost'),
                  dict(event='INITIAL_PROGRAM', family='boost', program=program, parameters=parameters),
                  dict(screen_start, phase='OOF'), dict(screen_start, phase='OOF'),
                  dict(event='DIAGNOSIS', task='binary', parent_sha256='1'*64, sha256='3'*64, fold_rows=[36, 36]),
                  dict(event=KIND, parent_model_sha256='1'*64, parent_program=program, parameters=parameters,
                       proposed_program=self.child.to_dict(), SEARCH_risk=.25, diagnosis_sha256='3'*64, TRAIN_rows=72)]
        for sequence, event in enumerate(events):
            event['sequence'] = sequence
        report = dict(events=events, screening_evaluated_losses=dict(losses), native_fits=4, OOF_fits=2,
                      scalar_trees=4, status='STOPPED_NO_RETRY')
        self.assertEqual(validate_lineage(report), dict(proved_rollbacks=1))

        for wrong_losses, winner in ((dict(boost=.3, bag=.5), 'boost'),
                                     (dict(boost=.25, bag=.5), 'bag'),
                                     (dict(boost=.25, bag=.25), 'boost')):
            with self.subTest(losses=wrong_losses, winner=winner):
                changed = deepcopy(report)
                changed['events'][2].update(losses=wrong_losses, parent=winner)
                changed['screening_evaluated_losses'] = dict(wrong_losses)
                with self.assertRaisesRegex(ValueError, 'exact recorded screening winner and SEARCH loss'):
                    validate_lineage(changed)
        wrong_summary = dict(report, screening_evaluated_losses=dict(boost=.3, bag=.5))
        with self.assertRaisesRegex(ValueError, 'exact recorded screening winner and SEARCH loss'):
            validate_lineage(wrong_summary)


if __name__ == '__main__':
    unittest.main()
