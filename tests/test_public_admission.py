"""Scalable public dispatch and metadata admission; no learner or tree fits."""
from array import array
import unittest
from importlib.util import find_spec
from unittest.mock import patch
import morphtree
from morphtree import scalable
from morphtree.persistence import LoadLimits, decode_json_bytes
from morphtree.scalable_data import Resources,Table

class PublicAdmission(unittest.TestCase):
    @unittest.skipUnless(find_spec('sklearn'), 'scikit-learn is optional')
    def test_clone_preserves_legacy_research_policy(self):
        from sklearn.base import clone

        operators = ('growth_policy:depthwise',)
        model = morphtree.MorphTree.research(operators=operators, max_mutations=1)
        duplicate = clone(model)
        self.assertEqual(duplicate.mode, 'research')
        self.assertEqual(duplicate.get_params()['max_mutations'], 1)
        self.assertEqual(duplicate.get_params()['operators'], operators)
        self.assertFalse(duplicate._evolving_program)

    def test_public_names_select_the_scalable_implementation(self):
        self.assertIs(morphtree.MorphTreeClassifier,scalable.MorphTreeClassifier)
        self.assertIs(morphtree.MorphTreeRegressor,scalable.MorphTreeRegressor)

    def test_json_resource_check_carries_an_escape_across_reservations(self):
        prefix = b'{"value":"'
        content = b'a' * (4096 - len(prefix))
        raw = prefix + content + bytes((92, 34, 34, 125))
        admitted = []
        result = decode_json_bytes(raw, reserve=lambda amount, reason: admitted.append((amount, reason)))
        self.assertEqual(result["value"], content.decode("ascii") + '"')
        initial = 4096 + len(raw) * 12
        after_escape = initial + 1024 + 128 + 512 + 8 * (len(content) + 7)
        self.assertEqual([amount for amount, _ in admitted[:4]],
                         [initial, initial + 1024, after_escape, after_escape + 16])
        broken = raw[:-1] + b', "value": null}'
        with self.assertRaisesRegex(ValueError, "Duplicate JSON key"):
            decode_json_bytes(broken)
        with self.assertRaisesRegex(ValueError, "JSON nesting depth"):
            decode_json_bytes(b'{"value": ["[", {"x": []}]}', LoadLimits(max_json_depth=2))

    def test_marked_source_is_rejected_before_backend_binding(self):
        class MarkedSource:
            _morphtree_sealed = True

            def __iter__(self):
                raise AssertionError('Marked data must not be read')

        X, y = [[0], [1], [2], [3]], [0, 1, 0, 1]
        for features, targets in ((MarkedSource(), y), (X, MarkedSource())):
            model = morphtree.MorphTreeClassifier(checkpoint_dir=None)
            with patch('morphtree.native_lab_backend.bind_backend') as bind:
                with self.assertRaisesRegex(ValueError, 'Controlled sources'):
                    model.fit(features, targets)
                bind.assert_not_called()
            self.assertEqual(model.last_attempt_['native_fits'], 0)

        import numpy as np
        masked_x = np.ma.array(X, mask=[[True], [False], [False], [False]])
        masked_y = np.ma.array(y, mask=[True, False, False, False])
        for features, targets in ((masked_x, y), (X, masked_y)):
            model = morphtree.MorphTreeClassifier(checkpoint_dir=None)
            with patch('morphtree.native_lab_backend.bind_backend') as bind:
                with self.assertRaisesRegex(ValueError, 'NumPy masked'):
                    model.fit(features, targets)
                bind.assert_not_called()
            self.assertEqual(model.last_attempt_['native_fits'], 0)

    def test_large_shape_reaches_column_reader_without_legacy_caps(self):
        # Metadata only: deliberately no feature values or column allocation.
        # Controlled headroom makes this a deterministic admission test, not a
        # claim of actual hardware capacity or successful large-data training.
        class ShapeOnly:
            shape=(100003,129)
        class BeforeColumns(Exception):pass
        def resources():
            value=Resources(2*1024**3,30)
            value.available_bytes_snapshot=4*1024**3
            value.memory_observation={'scope':'DETERMINISTIC_TEST_HEADROOM_NOT_OBSERVED_RAM'}
            return value
        for task in ('binary','multiclass','regression'):
            y=array('d',(i/100003 for i in range(100003))) if task=='regression' else array('I',(i%(3 if task=='multiclass' else 2) for i in range(100003)))
            cls=morphtree.MorphTreeRegressor if task=='regression' else morphtree.MorphTreeClassifier
            model=cls(random_state=42,checkpoint_dir=None)
            with self.subTest(task=task),patch.object(model,'_resources',side_effect=resources),patch.object(Table,'read',side_effect=BeforeColumns) as read,patch('morphtree.api._new_user_session',side_effect=AssertionError('Legacy admission must not run')):
                with self.assertRaises(BeforeColumns):model.fit(ShapeOnly(),y)
                self.assertEqual(read.call_count,1)
                plan=model.last_attempt_['resource_plan']
                self.assertEqual((plan['rows'],plan['features']),(100003,129))
                self.assertEqual(model.last_attempt_['native_fits'],0)

if __name__=='__main__':unittest.main()
