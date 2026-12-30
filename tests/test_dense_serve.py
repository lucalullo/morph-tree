"""Zero-fit equivalence of dense prediction blocks and the scalar TRAIN reader."""
import unittest
from unittest.mock import patch

import numpy as np

from morphtree.operation_limits import OperationDeadlineExceeded, OperationReservationExceeded
from morphtree.scalable import _read_numeric_source
from morphtree.scalable_data import Input, Resources


def _read(x, start, stop, *, fitted, budget=None):
    source = Input(x)
    if fitted:
        source.fitted_kinds = ("numeric",) * source.width
    return _read_numeric_source(source, budget or Resources(32 << 20, 15), start, stop)


class DensePredictionBlocks(unittest.TestCase):
    def test_exact_bytes_for_strides_extremes_and_noncanonical_nan(self):
        for dtype, word, payload in ((np.float32, np.uint32, 0xFFC00051),
                                     (np.float64, np.uint64, 0xFFF8000000000051)):
            info = np.finfo(dtype)
            tiny = info.smallest_subnormal
            pattern = np.array([0., -0., tiny, -tiny, info.max, -info.max, np.nan, 0.], dtype=dtype)
            pattern.view(word)[-1] = payload
            for n in (31, 32, 4096, 4097, 16385):
                with self.subTest(dtype=dtype, rows=n):
                    x = np.resize(pattern, (n + 2, 5))[::-1, ::-2]
                    x[[0, -1]] = np.inf  # Outside the requested block.
                    x.flags.writeable = False
                    reference = _read(x, 1, n + 1, fitted=False)
                    result = _read(x, 1, n + 1, fitted=True)
                    self.assertEqual((len(result), result.kinds, result.vocab, result.names),
                                     (n, ("numeric",) * 3, ((),) * 3, None))
                    for actual, expected in zip(result.columns, reference.columns, strict=True):
                        self.assertEqual(actual.typecode, "d")
                        # Value comparisons alone hide signed zero and NaN payload differences.
                        self.assertEqual(actual.tobytes(), expected.tobytes())

    def test_infinities_and_invalid_bounds_are_rejected(self):
        for fitted in (False, True):
            for dtype in (np.float32, np.float64):
                x = np.zeros((4097, 1), dtype=dtype)
                for sign in (-1, 1):
                    x[-1, 0] = sign * np.inf
                    with self.assertRaises(ValueError):
                        _read(x, 0, len(x), fitted=fitted)
                for bounds in ((-1, 32), (1, 1), (2, 1), (0, len(x) + 1)):
                    with self.assertRaises(ValueError):
                        _read(x, *bounds, fitted=fitted)

    def test_same_workspace_boundary_and_expired_deadline(self):
        x = np.zeros((32, 2), dtype=np.float64)
        minimum = x.size * 10 + x.shape[1] * 256
        # Isolate the admission boundary from unrelated process RSS fluctuations.
        with patch("morphtree.scalable_data.resident_bytes", return_value=0):
            for fitted in (False, True):
                _read(x, 0, len(x), fitted=fitted, budget=Resources(minimum, 15))
                with self.assertRaises(OperationReservationExceeded):
                    _read(x, 0, len(x), fitted=fitted, budget=Resources(minimum - 1, 15))
                expired = Resources(minimum, 15)
                expired.deadline = 0.
                with self.assertRaises(OperationDeadlineExceeded):
                    _read(x, 0, len(x), fitted=fitted, budget=expired)
