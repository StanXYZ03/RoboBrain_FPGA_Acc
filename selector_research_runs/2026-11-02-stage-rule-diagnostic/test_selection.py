"""CPU checks against an independent scalar Algorithm1 reference."""
import math
from pathlib import Path
import tempfile
import unittest

import torch
import stage_contract as C
from selection import select, coverage


def scalar_reference(features, k):
    rows = features.double().tolist()
    rows = [[v / math.sqrt(sum(x*x for x in row)) for v in row] for row in rows]
    def distance(i, j):
        return min(2., max(0., 1 - sum(a*b for a, b in zip(rows[i], rows[j]))))
    first = max(range(len(rows)), key=lambda i: (min(distance(i, j) for j in range(len(rows)) if j != i), -i))
    selected = [first]
    while len(selected) < k:
        selected.append(max((i for i in range(len(rows)) if i not in selected),
                            key=lambda i: (min(distance(i, j) for j in selected), -i)))
    return sorted(selected)


class Tests(unittest.TestCase):
    def test_scalar_reference(self):
        for seed in range(5):
            values = torch.randn(20, 9, generator=torch.Generator().manual_seed(seed))
            for k in (1, 4, 20):
                self.assertEqual(select(values, k), scalar_reference(values, k))

    def test_identical_ties_and_excluded_diagonal(self):
        self.assertEqual(select(torch.ones(120, 4), 96), list(range(96)))
        features = torch.tensor([[1., 0.], [1., 0.], [0., 1.]])
        self.assertEqual(select(features, 1), [2])

    def test_no_mutation(self):
        values = torch.randn(100, 3)
        prior = values.clone()
        select(values)
        self.assertTrue(torch.equal(values, prior))

    def test_invalid_input(self):
        for value, k in ((torch.zeros(100, 3), 96), (torch.ones(2, 3), 3),
                         (torch.ones(2, 3), 0), (torch.ones(2, 3), True),
                         (torch.ones(2, 3, dtype=torch.long), 1),
                         (torch.full((100, 3), float('nan')), 96)):
            with self.assertRaises(ValueError):
                select(value, k)

    def test_coverage_descriptor(self):
        values = torch.eye(4)
        self.assertEqual(coverage(values, [0, 1]), dict(mean_nearest_cosine_distance=.5, max_nearest_cosine_distance=1.))

    def test_budget_exact(self):
        records = [dict(sample_id=str(i)) for i in range(32)]
        plan = C.operations(records)
        self.assertEqual(sum(v[-1] == 'vision' for v in plan), 96)
        self.assertEqual(sum(v[-1] == 'language' for v in plan), 192)
        with tempfile.TemporaryDirectory() as directory:
            budget = C.Budget(Path(directory) / 'events', plan)
            try:
                with self.assertRaises(ValueError):
                    with budget.attempt(*plan[1]):
                        pass
                self.assertEqual(budget.cursor, 0)
                for event in plan:
                    with budget.attempt(*event):
                        pass
                with self.assertRaises(ValueError):
                    with budget.attempt(*plan[0]):
                        pass
                self.assertEqual(budget.used, dict(forward=288, backward=0, update=0))
            finally:
                budget.close()

    def test_failed_attempt_consumed(self):
        plan = C.operations([dict(sample_id=str(i)) for i in range(32)])
        with tempfile.TemporaryDirectory() as directory:
            budget = C.Budget(Path(directory) / 'events', plan)
            try:
                with self.assertRaises(RuntimeError):
                    with budget.attempt(*plan[0]):
                        raise RuntimeError('synthetic')
                self.assertEqual(budget.used['forward'], 1)
                with self.assertRaises(ValueError):
                    with budget.attempt(*plan[1]):
                        pass
            finally:
                budget.close()


if __name__ == '__main__':
    torch.set_num_threads(1)
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    C.write(C.ROOT / 'CPU_SELECTION_TESTS.json', dict(status='PASS' if result.wasSuccessful() else 'FAIL',
        tests=result.testsRun, errors=len(result.errors), failures=len(result.failures),
        source_sha256={name: C.sha(C.ROOT / name) for name in ('stage_contract.py', 'selection.py', 'test_selection.py')},
        model_calls=0, head_calls=0, backwards=0, updates=0, CUDA_initialized=torch.cuda.is_initialized()))
    raise SystemExit(0 if result.wasSuccessful() else 1)
