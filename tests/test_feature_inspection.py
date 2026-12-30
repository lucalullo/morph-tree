"""Zero-fit feature inspection of artificial but executable fitted graphs."""
from dataclasses import asdict, replace
import unittest
from unittest.mock import patch

import numpy as np

from morphtree import MorphTreeClassifier, MorphTreeRegressor
from morphtree.booster import BinaryHistogramBooster
from morphtree.config import AlgorithmGenome, HyperParams
from morphtree.feature_inspection import (explain_prediction, feature_importances, get_feature_importance,
                                           get_feature_interactions, get_feature_report, permutation_importance)
from morphtree.persistence import decode_booster, decode_multiclass_booster
from morphtree.scalable import Family, _Scalable
from morphtree.scalable_backend import ScalableBackend
from morphtree.scalable_data import Encoder, Resources
from morphtree.tree import TreeNode


def _leaf(value, depth):
    return asdict(TreeNode(value=value, depth=depth))


def _split(feature, left, right, depth, cut=1):
    return asdict(TreeNode(is_leaf=False, feature=feature, left=left, right=right,
                           threshold_bin=cut, depth=depth))


def _fixture(task='regression', *, family='boost', constant=False, categorical=False, named=False):
    hp = HyperParams(n_estimators=1, max_depth=2, max_leaves=3, learning_rate=.5)
    genome = AlgorithmGenome()
    columns = [dict(kind='numeric'), dict(kind='numeric'), dict(kind='numeric')]
    nominal = {}
    cuts = [[0.], [0.], [0.]]
    if categorical:
        columns[1] = dict(kind='categorical', vocabulary=['["s","A"]', '["s","B"]'])
        nominal[1] = 2
        cuts[1] = [0, 1, 2]
    backend = ScalableBackend(nominal)
    names = ['signal', '<category>', 'null'] if named else None
    encoder = Encoder.from_state(dict(schema='SCALABLE_TRAIN_ENCODER_1', names=names, columns=columns),
                                 Resources(32*1024**2, 10))
    k = 3 if task == 'multiclass' else 1
    members = []
    for scale in ((1., 2.) if family == 'bag' else (1.,)):
        trees = []
        for i in range(k):
            nodes = [_leaf(0., 0)] if constant else [
                _split(0, 1, 2, 0), _leaf(-4*scale, 1), _split(1, 3, 4, 1),
                _leaf(2*scale*(i+1), 2), _leaf(4*scale*(i+1), 2)]
            trees.append(dict(nodes=nodes))
        raw = dict(base_score=[0.]*k if k > 1 else 0., n_features=3,
                   binner=dict(max_bins=hp.max_bins, policy='quantile', thresholds=cuts),
                   steps=[hp.learning_rate]*k, trees=trees)
        member = (decode_multiclass_booster(raw, hp, backend, k, 'softmax', genome=genome) if k > 1 else
                  decode_booster(raw, genome, hp, backend, objective='squared_error' if task == 'regression' else 'binary_logloss'))
        members.append(member)
    estimator = MorphTreeRegressor() if task == 'regression' else MorphTreeClassifier()
    estimator.classes_ = [] if task == 'regression' else ['A', 'B', 'C'][:3 if k > 1 else 2]
    estimator.model_ = Family(task, genome, hp, encoder, members, family)
    estimator.task_ = task
    estimator.report_ = dict(scope='ARTIFICIAL_UNIT_WEIGHTS_ZERO_FITS', native_fits=0, events=[])
    return estimator


class FeatureInspection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        guard = patch.object(BinaryHistogramBooster, 'fit', side_effect=AssertionError('No fit allowed'))
        guard.start()
        cls.addClassCleanup(guard.stop)
        guard2 = patch.object(_Scalable, 'fit', side_effect=AssertionError('No public fit allowed'))
        guard2.start()
        cls.addClassCleanup(guard2.stop)

    def test_structure_constant_variants_and_class_scope(self):
        for task in ('regression', 'binary', 'multiclass'):
            for family in ('boost', 'bag'):
                model = _fixture(task, family=family)
                report = get_feature_report(model)
                self.assertEqual(report['total_splits'], report['total_trees']*2)
                np.testing.assert_array_equal(feature_importances(model), [.5, .5, 0.])
                self.assertEqual(report['features'][0]['root_count'], report['total_trees'])
                self.assertEqual(report['features'][1]['mean_depth'], 1.)
                self.assertEqual(report['features'][2]['tree_count'], 0)
                self.assertEqual(report['by_class'] is not None, task == 'multiclass')
                if task == 'multiclass':
                    self.assertEqual([x['class_label'] for x in report['by_class']], model.classes_)
                interaction = get_feature_interactions(model)['interactions']
                self.assertEqual(len(interaction), 1)
                self.assertEqual((interaction[0]['index_a'], interaction[0]['index_b']), (0, 1))
                self.assertEqual(interaction[0]['tree_count'], report['total_trees'])
        model = _fixture(constant=True)
        np.testing.assert_array_equal(feature_importances(model), [0., 0., 0.])
        self.assertEqual(get_feature_interactions(model)['interactions'], [])
        model._retained_variants = {'selected': dict(model=model.model_, origin='fixture', source_role='TRAIN'),
                                    'pure': dict(model=_fixture().model_, origin='fixture2', source_role='TRAIN')}
        self.assertEqual(get_feature_report(model, variant='pure')['total_splits'], 2)
        self.assertEqual(get_feature_report(model)['total_splits'], 0)
        with self.assertRaises(ValueError):
            get_feature_report(model, variant='tuned')

    def test_permutation_and_serialization_non_mutation(self):
        model = _fixture()
        X = np.array([[-1,-1,0], [1,-1,0], [-1,1,1], [1,1,1]]*8, dtype=float)
        original = X.copy()
        y = model.predict(X)
        packet = model.model_.packet()
        report = get_feature_importance(model, X, y, method='permutation', n_repeats=5, random_state=8)
        self.assertEqual(report['baseline_loss'], 0.)
        self.assertEqual(report['features'][0]['index'], 0)
        self.assertGreater(report['features'][0]['importance'], 0.)
        self.assertEqual(report['features'][-1]['importance'], 0.)
        self.assertEqual(report, permutation_importance(model, X, y, random_state=8))
        grouped = permutation_importance(model, X, y, groups=list(range(len(X))))
        self.assertTrue(all(x['importance'] == 0. for x in grouped['features']))
        np.testing.assert_array_equal(X, original)
        np.testing.assert_array_equal(model.predict(X), y)
        self.assertEqual(model.model_.packet(), packet)

        # A finite MSE and finite mean delta can have an unrepresentable sum.
        tree = model.model_.models[0].trees[0]
        tree.nodes = tuple(replace(node, value=node.value * 3e153) for node in tree.nodes)
        large = model.permutation_importance(X, model.predict(X), n_repeats=5, random_state=8)
        row = large['features'][0]
        self.assertGreater(row['importance'], np.finfo(float).max / 5)
        self.assertAlmostEqual(row['importance'] / 1e307, sum(v / 1e307 for v in row['values']) / 5)

    def test_categorical_missing_explanation_reconstruction(self):
        for task in ('regression', 'binary', 'multiclass'):
            for family in ('boost', 'bag'):
                model = _fixture(task, family=family, categorical=True)
                X = [[-1., 'C', 0], [1., 'A', 1], [1., None, 2], [None, 'B', 0]]
                ref = [[0., 'B', 0], [1., 'UNSEEN', 1]]
                report = explain_prediction(model, X, reference=ref, n_orders=3, random_state=2)
                expected = model.predict(X).reshape(-1,1) if task == 'regression' else model.predict_proba(X)
                reference_prediction = model.predict(ref).reshape(-1,1) if task == 'regression' else model.predict_proba(ref)
                np.testing.assert_allclose(report['predictions'], expected, rtol=0., atol=1e-14)
                np.testing.assert_allclose(report['baseline'], reference_prediction.mean(axis=0), rtol=0., atol=1e-14)
                np.testing.assert_allclose(np.asarray(report['contributions']).sum(axis=1) + report['baseline'], expected, atol=1e-14)
                np.testing.assert_array_equal(np.asarray(report['contributions'])[:,2,:], 0.)
                self.assertEqual(report, explain_prediction(model, X, reference=ref, n_orders=3, random_state=2))
                if task != 'regression':
                    only_A = permutation_importance(model, X, ['A']*4, n_repeats=2)
                    self.assertAlmostEqual(only_A['baseline_loss'], -np.log(expected[:, 0]).mean())
                    self.assertIsNone(only_A['by_class'][1]['baseline_loss'])
                    self.assertIsNone(only_A['features'][0]['by_class'][1]['importance'])
                    self.assertEqual([row['observations'] for row in only_A['by_class']],
                                     [4] + [0] * (len(model.classes_) - 1))

        # Two different paths telescope to the same result. Check assignment
        # to individual columns, including the zero effect of the unused field.
        model = _fixture()
        for seed, deltas in ((0, [3., 1., 0.]), (1, [4., 0., 0.])):
            report = model.explain_prediction([[1., 1., 1.]], reference=[[-1., -1., 0.]],
                                              n_orders=1, random_state=seed)
            np.testing.assert_array_equal(np.asarray(report['contributions'])[0, :, 0], deltas)

        model = _fixture(constant=True)
        model.model_.models[0].base_score = float(np.finfo(float).max)
        report = model.explain_prediction([[0., 0., 0.]], reference=[[1., 1., 1.]] * 3)
        self.assertEqual(report['baseline'], [np.finfo(float).max])

    def test_notebook_previews_preserve_values_and_escape_names(self):
        import json
        model = _fixture('binary')
        X = [[-1., 1., 0.], [1., -1., 0.]]
        reports = [
            (model.get_feature_report(), 'Split share'),
            (model.get_feature_interactions(), 'Feature pair'),
            (model.permutation_importance(X, ['A', 'B'], n_repeats=1), 'Mean loss change'),
            (model.explain_prediction(X, reference=X[:1], n_orders=1), 'Prediction'),
        ]
        for report, title in reports:
            with self.subTest(method=report['method']):
                before = json.dumps(report)
                html = report._repr_html_()
                self.assertIn(title, repr(report))
                self.assertIn(title, html)
                self.assertIn('<caption', html)
                self.assertIn('scope="row"', html)
                self.assertIn('scope="col"', html)
                self.assertEqual(json.dumps(report), before)
        contrast = reports[-1][0]
        contrast['output_names'][1] = 'B & <script>'
        contrast['features'][0] = 'cost\n<th>'
        self.assertIn('B &amp; &lt;script&gt;', contrast._repr_html_())
        self.assertIn('&lt;th&gt;', contrast._repr_html_())
        self.assertNotIn('cost\n<th>', repr(contrast))
        self.assertIn('No feature pairs observed', _fixture(constant=True).get_feature_interactions()._repr_html_())

    def test_feature_preview_is_bounded(self):
        report = _fixture().get_feature_report()
        report['features'][0]['feature'] = 'x' * 10_000
        report['features'] = report['features'] * 10
        for output in (repr(report), report._repr_html_()):
            self.assertIn('Showing 20 of 30', output)
            self.assertNotIn('x' * 100, output)
        self.assertEqual(len(report['features']), 30)

    def test_invalid_or_controlled_input_and_display(self):
        model = _fixture('binary', named=True)
        self.assertIn('&lt;category&gt;', get_feature_report(model)._repr_html_())
        for method in (lambda: get_feature_importance(model, method='gain'),
                       lambda: get_feature_importance(model, [[1.]], [1.]),
                       lambda: permutation_importance(model, [[1.]], [1.], n_repeats=0),
                       lambda: explain_prediction(model, [[1.]], reference=[[2.]], n_orders=0)):
            with self.assertRaises(ValueError):
                method()
        pos = _fixture('binary')
        class Protected(list):
            _morphtree_sealed = True
        for method in (lambda: permutation_importance(pos, Protected([[1., 2., 3.]]), ['A']),
                       lambda: permutation_importance(pos, [[1., 2., 3.]], Protected(['A'])),
                       lambda: permutation_importance(pos, [[1., 2., 3.]], ['A'], groups=Protected([0])),
                       lambda: explain_prediction(pos, [[1.,2.,3.]], reference=Protected([[1.,2.,3.]])),
                       lambda: permutation_importance(pos, [[1., 2., 3.]], ['unseen'])):
            with self.assertRaises(ValueError):
                method()


if __name__ == '__main__':
    unittest.main()
