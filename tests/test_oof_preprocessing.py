"""OOF storage, schema and source-lineage regression checks; no fitted learner required."""
from array import array
from collections import Counter
from dataclasses import replace
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from morphtree import experimental_bag, scalable
from morphtree.scalable_data import Encoder, Input, Table
from morphtree.scalable_receipts import data_identity


class Budget:
    def reserve(self, size, description):
        self.check()
        if size > 16 * 1024 * 1024:
            raise MemoryError(description)

    def check(self):
        pass


class FoldPreprocessing(unittest.TestCase):
    def prepare(self, rows):
        source = Input(rows)
        budget = Budget()
        table = Table.read(source, budget)
        train = table.take([3, 4, 1, 0, 2, 5])
        declared = scalable._oof_declared_kinds(source)
        return scalable._oof_tables(train, [2, 1, 4], [0, 3, 5], declared, budget)

    def test_only_fit_rows_define_schema_identity_and_sampling_indices(self):
        rows = [[0., 'outside', None], [1., 'b', None], [2., None, None],
                [3., 'outside', None], [4., 'a', None], [5., None, None]]
        changed = [r[:] for r in rows]
        changed[0] = [123., 'held-first', 'only-outside']
        changed[3] = [-123., 'held-second', 'more-outside']
        fit, held = self.prepare(rows)
        other, other_held = self.prepare(changed)
        labels = array('d', [1., 4., 2.])
        self.assertEqual(data_identity(fit, labels, 'TRAIN'), data_identity(other, labels, 'TRAIN'))
        self.assertEqual(fit.kinds, ('numeric', 'categorical', 'numeric'))
        self.assertEqual(fit.vocab, other.vocab)
        self.assertEqual(len(fit.vocab[1]), 2)
        self.assertEqual(fit.columns[1].tolist(), [1, 2, 0])
        self.assertEqual(fit.columns[1], other.columns[1])
        self.assertEqual(list(fit.indices), [1, 4, 2])
        sampled = other.take([2, 0, 2]).take([2, 1])
        self.assertEqual(list(sampled.indices), [2, 1])
        self.assertEqual(list(sampled.column(0)), [2., 1.])
        self.assertEqual([r[1] for r in sampled], [0, 1])
        self.assertTrue(all(math.isnan(v) for v in fit.column(2)))
        for view in (held, other_held.take([2, 1, 0]).take([1, 2])):
            self.assertEqual(view.kinds[2], 'numeric')
            self.assertTrue(all(math.isnan(v) for v in view.column(2)))
            self.assertTrue(all(math.isnan(row[2]) for row in view))
        self.assertEqual(list(other_held.column(0)), [-123., 123., 5.])
        # Use the expected TRAIN encoder to exercise actual scoring for new
        # categories. Building an encoder from a saved state performs no fit.
        enc = Encoder.from_state(dict(schema='SCALABLE_TRAIN_ENCODER_1', names=None, columns=[
            dict(kind='numeric'), dict(kind='categorical', vocabulary=sorted(fit.vocab[1])), dict(kind='numeric')]), Budget())
        result = enc.transform(other_held)
        self.assertEqual(list(result.column(1)), [4, 4, 3])
        self.assertTrue(all(math.isnan(v) for v in result.column(2)))

    def test_explicit_schema_takes_priority(self):
        try:
            import pandas as pd
        except ImportError:
            self.skipTest('pandas is optional')
        for dtype in ('category', 'string', object):
            series = pd.Series(['held', None, None, 'new', None, None], dtype=dtype)
            frame = pd.DataFrame({'x': series, 'numeric': pd.Series([1., None, None, 3., None, None],
                                                                     dtype='Float64')})
            fit, held = self.prepare(frame)
            self.assertEqual(fit.names, ('x', 'numeric'))
            self.assertEqual(fit.kinds, ('numeric' if dtype is object else 'categorical', 'numeric'))
            self.assertEqual(fit.vocab, ((), ()))
            self.assertEqual(list(held.column(1))[:2], [3., 1.])
            if dtype is object:
                self.assertTrue(all(math.isnan(v) for v in held.column(0)))
            else:
                enc = Encoder.from_state(dict(schema='SCALABLE_TRAIN_ENCODER_1', names=['x','numeric'],
                        columns=[dict(kind='categorical', vocabulary=[]),dict(kind='numeric')]), Budget())
                self.assertEqual(list(enc.transform(held).column(0)), [2, 2, 1])

    def test_known_feature_type_mismatch_remains_an_error(self):
        rows = [[0., 'outside', None], [1., 'b', None], [2., None, None],
                [3., 'outside', None], [4., 'a', None], [5., None, None]]
        rows[0][0] = 'mixed'
        with self.assertRaisesRegex(ValueError, 'Mixed string/numeric'):
            self.prepare(rows)

    def test_numpy_declared_dtypes_and_object_inference(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest('numpy is optional')
        for data, dtype, expected in (([['cat']], 'U', 'categorical'),
                                      ([[1.]], 'f8', 'numeric'), ([[1]], 'i8', 'numeric'),
                                      ([[True]], 'bool', 'numeric'), ([['cat']], object, None)):
            source = Input(np.array(data, dtype=dtype))
            self.assertEqual(scalable._oof_declared_kinds(source), (expected,))
        source = Input(np.array([['cat']], dtype=object))
        source.fitted_kinds = ('categorical',)
        self.assertEqual(scalable._oof_declared_kinds(source), ('categorical',))

    def test_declared_string_column_missing_in_entire_input(self):
        try:
            import pandas as pd
        except ImportError:
            self.skipTest('pandas is optional')
        fit, held = self.prepare(pd.DataFrame({'c': pd.Series([pd.NA]*6, dtype='string')}))
        self.assertEqual(fit.kinds, ('categorical',))
        self.assertEqual(fit.vocab, ((),))
        self.assertEqual(list(fit.column(0)), [0]*3)
        saved = dict(schema='SCALABLE_TRAIN_ENCODER_1', names=['c'],
                     columns=[dict(kind='categorical', vocabulary=[])])
        self.assertEqual(list(Encoder.from_state(saved, Budget()).transform(held).column(0)), [1]*3)

    def test_opt_in_bag_checks_exact_fold_and_reconstructs_it_for_plans(self):
        from morphtree.backend import PythonBackend
        from morphtree.config import AlgorithmGenome, HyperParams
        budget = Budget()
        source = Input([[1., 'a', None], [2., 'held', 'held-only'], [3., 'b', None],
                        [4., 'else', None]])
        train = Table.read(source, budget).take([3, 0, 1, 2])
        fit_ids, held_ids = [1, 3], [0, 2]
        schema = scalable._oof_declared_kinds(source)
        fit, held = scalable._oof_tables(train, fit_ids, held_ids, schema, budget)
        y = array('d', [4., 1., 2., 3.])
        yfit = array('d', [y[i] for i in fit_ids])
        genome = AlgorithmGenome()
        params = HyperParams(n_estimators=1, row_fraction=1., feature_fraction=1.)
        member = SimpleNamespace(backend=PythonBackend(), genome=genome,
                                 params=replace(params, n_estimators=1, learning_rate=1.))
        family = scalable.Family('regression', genome, params, None, [member], 'bag')
        family.packet = lambda: {'fixture': 'capture-only'}
        family._comparison_context = dict(TRAIN=data_identity(fit, yfit, 'TRAIN'), seed=42)
        observer = experimental_bag.BagMemberIntrospection.__new__(experimental_bag.BagMemberIntrospection)
        observer._begun = True
        observer.strategy, observer.seed = 'guided', 42
        observer._bound_table, observer._block_folds = train, [held_ids, fit_ids]
        observer.capture_counts, observer.member_traces, observer.train_members = Counter(), {}, {}
        observer.label_typecode, observer.y = 'd', y
        original = data_identity(train.take(fit_ids), yfit, 'TRAIN')
        current = family._comparison_context['TRAIN']
        self.assertNotEqual(current, original)
        with self.assertRaisesRegex(ValueError, 'original complementary'):
            observer.capture(family, train.take(held_ids), [0.,0.], [[0.,0.]], budget)
        family._comparison_context['TRAIN'] = original
        with self.assertRaisesRegex(ValueError, 'matching complementary'):
            observer.capture(family, held, [0.,0.], [[0.,0.]], budget)
        family._comparison_context['TRAIN'] = current
        observer.capture(family, held, [0.,0.], [[0.,0.]], budget)
        trace = observer.member_traces[experimental_bag.program_key(family)][0]
        self.assertEqual(trace['declared_kinds'], schema)
        self.assertEqual(trace['fit'], fit_ids)
        self.assertNotIn('fit_table', trace)
        observer.parents = {scalable.digest(family.packet()): {}}
        observer.wall_CPU = [0., 0.]
        observer.independent_groups_assumed = observer.fixed_program_bank_before_labels = False

        class ReachedPlan(Exception):
            pass
        def inspect(family, replayed, scored, labels, seed, check):
            self.assertEqual(data_identity(replayed, labels, 'TRAIN'), current)
            self.assertEqual(list(scored.indices), list(held.indices))
            self.assertTrue(all(math.isnan(value) for value in scored.column(2)))
            raise ReachedPlan()
        with patch.object(experimental_bag.MutationIntrospection,'diagnose'), \
                patch.object(experimental_bag,'plans', side_effect=inspect), self.assertRaises(ReachedPlan):
            observer.diagnose(family,[0.]*len(y),observer._block_folds,[],train,y,budget)


if __name__ == '__main__':
    unittest.main()
