import unittest

from buffering import schedule


class BufferingTests(unittest.TestCase):
    def test_serial(self):
        self.assertEqual(schedule([3] * 4, [5] * 4, 1)[0], 32)

    def test_double_compute_bound(self):
        self.assertEqual(schedule([3] * 4, [5] * 4, 2)[0], 23)

    def test_double_memory_bound(self):
        self.assertEqual(schedule([5] * 4, [3] * 4, 2)[0], 23)

    def test_eight_buffers_do_not_multiply_bandwidth(self):
        self.assertEqual(schedule([5] * 40, [3] * 40, 2)[0], schedule([5] * 40, [3] * 40, 8)[0])

    def test_no_buffer_reused_before_compute_finishes(self):
        _, rows = schedule([3, 8, 2, 4, 1, 9], [1, 2, 8, 4, 9, 3], 2)
        for i in range(2, len(rows)):
            self.assertGreaterEqual(rows[i]['load_start_ms'], rows[i - 2]['compute_end_ms'])

    def test_invalid(self):
        for a, b, n in (([], [], 1), ([1], [1], 0), ([1], [], 1), ([-1], [1], 1)):
            with self.assertRaises(ValueError):
                schedule(a, b, n)


if __name__ == '__main__':
    unittest.main()
