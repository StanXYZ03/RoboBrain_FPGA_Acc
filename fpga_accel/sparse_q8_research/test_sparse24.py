import unittest

import numpy as np

from sparse24 import PAIRS, pack, prune, sparse_dot_blocks, unpack


class Sparse24Tests(unittest.TestCase):
    def raw(self, seed=42):
        rng = np.random.default_rng(seed)
        raw = rng.integers(0, 256, (4, 3, 34), dtype=np.uint8)
        raw[..., :2] = np.array([1.0], dtype='<f2').view(np.uint8)
        return raw

    def test_round_trip(self):
        a = self.raw()
        b, p = prune(a)
        c = pack(b, p)
        self.assertEqual(c.nbytes * 34, a.nbytes * 21)
        np.testing.assert_array_equal(unpack(c), b)
        np.testing.assert_array_equal(b[..., :2], a[..., :2])

    def test_all_six_patterns(self):
        for pair in PAIRS:
            a = self.raw()
            a[..., 2:] = 0
            q = a[..., 2:].reshape(4, 3, 8, 4)
            q[..., pair[0]] = 7
            q[..., pair[1]] = 13
            b, p = prune(a)
            np.testing.assert_array_equal(unpack(pack(b, p)), a)

    def test_integer_dot(self):
        a, p = prune(self.raw())
        x = np.arange(96, dtype=np.int8).reshape(3, 32)
        expected = (a[..., 2:].copy().view(np.int8).astype(np.int32) * x.astype(np.int32)).sum(-1)
        np.testing.assert_array_equal(sparse_dot_blocks(pack(a, p), x), expected)

    def test_int8_minimum_not_overflowed(self):
        a = self.raw()
        a[..., 2:] = 0
        q = a[..., 2:].view(np.int8).reshape(4, 3, 8, 4)
        q[..., 3] = -128
        q[..., 2] = 127
        b, p = prune(a)
        self.assertTrue(np.all(p == np.array([2, 3])))
        np.testing.assert_array_equal(unpack(pack(b, p)), a)

    def test_ties_are_deterministic(self):
        a = self.raw()
        a[..., 2:] = 1
        b, p = prune(a)
        self.assertTrue(np.all(p == np.array([0, 1])))

    def test_activation_importance(self):
        a = self.raw()
        a[..., 2:] = 1
        importance = np.tile([0, 0, 1, 2], 24)
        b, p = prune(a, importance)
        self.assertTrue(np.all(p == np.array([2, 3])))

    def test_reserved_code_rejected(self):
        a, p = prune(self.raw())
        c = pack(a, p)
        c[0, 0, 2] = (int(c[0, 0, 2]) & 248) | 6
        with self.assertRaises(ValueError):
            unpack(c)

    def test_duplicate_positions_rejected(self):
        a, p = prune(self.raw())
        p[..., 1] = p[..., 0]
        with self.assertRaises(ValueError):
            pack(a, p)

    def test_cannot_hide_nonzero_values(self):
        a = self.raw()
        a[..., 2:] = 1
        _, p = prune(a)
        with self.assertRaises(ValueError):
            pack(a, p)

    def test_all_zero_and_negative_scale(self):
        a = self.raw()
        a[..., :2] = np.array([-1.5], dtype='<f2').view(np.uint8)
        a[..., 2:] = 0
        b, p = prune(a)
        np.testing.assert_array_equal(unpack(pack(b, p)), a)

    def test_nonfinite_scale_rejected(self):
        a = self.raw()
        a[0, 0, :2] = np.array([np.inf], dtype='<f2').view(np.uint8)
        with self.assertRaises(ValueError):
            prune(a)


if __name__ == '__main__':
    unittest.main()
