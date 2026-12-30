"""Differential checks for the numeric balance-weighted split shortcut."""
from dataclasses import replace
import math
import random
import unittest

from morphtree.backend import PythonBackend
from morphtree.config import AlgorithmGenome, HyperParams
from morphtree.tree import HistogramTree


BALANCED = ('OBJECTIVE_GAIN', 'BALANCE', 'MUL')


class InterpreterBackend(PythonBackend):
    def fast_split(self, hist, total, depth, genome, params):
        return NotImplemented


def histogram(counts, gradients, hessians=None):
    return [counts, gradients, counts[:] if hessians is None else hessians,
            [-v for v in gradients], [0.] * len(counts)]


class BalancedSplit(unittest.TestCase):
    def setUp(self):
        self.genome = AlgorithmGenome(split_program=BALANCED)
        self.params = HyperParams(min_samples_leaf=1, min_gain=0., l2=0.)

    def compare(self, hist, *, genome=None, params=None, depth=0):
        genome = self.genome if genome is None else genome
        params = self.params if params is None else params
        # Pure objective gain has a second automatic fast path in _best_split.
        self.assertEqual(genome.split_program, BALANCED)
        reference = HistogramTree(genome, params, InterpreterBackend())
        expected = reference._best_split({3: hist}, depth, [3])
        fast = PythonBackend()
        direct = fast.fast_split(hist, [math.fsum(row) for row in hist], depth, genome, params)
        self.assertIsNot(direct, NotImplemented)
        if expected is None:
            self.assertIsNone(direct)
        else:
            self.assertEqual((direct[0].hex(), *direct[1:]), (expected[0].hex(), *expected[2:]))
        actual = HistogramTree(genome, params, fast)._best_split({3: hist}, depth, [3])
        self.assertEqual(actual, expected)
        return actual

    def test_equal_and_rounded_ties(self):
        for epsilon, cut in ((0., 1), (2e-13, 1), (2e-12, 2)):
            with self.subTest(epsilon=epsilon):
                hist = histogram([0., 1., 1., 1.], [0., -1., -epsilon, 1. + epsilon])
                self.assertEqual(self.compare(hist)[2:], (cut, True))

    def test_raw_admission_and_unweighted_objective(self):
        hist = histogram([0., 3., 1.], [0., 3., -3.])
        # The unweighted gain is (9/3 + 9/1)/2. Balance multiplies it by 2/4.
        pure = HistogramTree(AlgorithmGenome(), self.params, PythonBackend())
        self.assertEqual(pure._best_split({3: hist}, 0, [3]), (6., 3, 1, True))
        self.assertEqual(self.compare(hist), (3., 3, 1, True))
        self.assertIsNone(self.compare(hist, params=replace(self.params, min_gain=3.)))
        below = math.nextafter(3., 0.)
        self.assertIsNotNone(self.compare(hist, params=replace(self.params, min_gain=below)))

    def test_missing_direction_and_support(self):
        params = replace(self.params, min_samples_leaf=2, min_hessian=.5)
        hist = histogram([2., 0., 2.], [2., 0., -2.], [.5, 0., .5])
        for policy in ('learned', 'left', 'right'):
            with self.subTest(policy=policy):
                genome = self.genome.mutate(missing_policy=policy)
                expected = (2, False) if policy == 'right' else (0, True)
                self.assertEqual(self.compare(hist, genome=genome, params=params)[2:], expected)
                stricter = replace(params, min_hessian=math.nextafter(.5, math.inf))
                self.assertIsNone(self.compare(hist, genome=genome, params=stricter))
                too_few = replace(params, min_samples_leaf=3)
                self.assertIsNone(self.compare(hist, genome=genome, params=too_few))

    def test_extreme_objectives(self):
        for scale in (1e-120, 1e150, 1e154, 1e160):
            with self.subTest(scale=scale):
                winner = self.compare(histogram([0., 4., 1.], [0., -scale, scale]))
                if scale <= 1e154:
                    self.assertTrue(math.isfinite(winner[0]))
                else:
                    self.assertIsNone(winner)

    def test_uncertainty_overflow_keeps_interpreter_behavior(self):
        hist = histogram([0., 3., 1.], [0., 3., -3.])
        hist[4][1] = 1e160
        fast = PythonBackend()
        self.assertIs(fast.fast_split(hist, [math.fsum(row) for row in hist], 0,
                                      self.genome, self.params), NotImplemented)
        for backend in (InterpreterBackend(), fast):
            with self.subTest(backend=type(backend).__name__), self.assertRaises(OverflowError):
                HistogramTree(self.genome, self.params, backend)._best_split({3: hist}, 0, [3])

    def test_numeric_histograms(self):
        rng = random.Random(4809)
        for i in range(96):
            with self.subTest(case=i):
                n = rng.randint(2, 18)
                size = rng.randint(2, 25)
                column = [rng.randrange(i % 2, size) for _ in range(n)]
                gradients = [rng.uniform(-1., 1.) for _ in range(n)]
                weights = [rng.uniform(.001, 2.) for _ in range(n)]
                hist = PythonBackend().histogram(
                    column, range(n), gradients, weights, [-v for v in gradients], weights, size)
                params = HyperParams(min_samples_leaf=1 + i % 3, l1=.02 * (i % 4), l2=.1 * (i % 7))
                genome = self.genome.mutate(
                    missing_policy=('learned', 'left', 'right')[i % 3],
                    regularization_policy='global' if i % 4 < 2 else 'depth_scaled')
                self.compare(hist, genome=genome, params=params, depth=i % 5)

    def test_other_programs_still_delegate(self):
        hist = histogram([0., 3., 1.], [0., 3., -3.])
        genome = AlgorithmGenome(split_program=('OBJECTIVE_GAIN', 'HESSIAN_BALANCE', 'MUL'))
        self.assertIs(PythonBackend().fast_split(hist, [math.fsum(row) for row in hist], 0,
                                                 genome, self.params), NotImplemented)


if __name__ == '__main__':
    unittest.main()
