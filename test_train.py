import json
import math
import unittest
from collections import Counter
from statistics import fmean, pstdev

import train


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = train.split()
        cls.training, cls.validation, cls.test = train.scale(*cls.raw)
        cls.saved = json.loads((train.ROOT / "web/run.json").read_text())

    def test_split_partitions_original_rows(self):
        rows = [row for group in self.raw for row, _, _ in group]
        self.assertEqual(sorted(rows), list(range(1, 179)))
        self.assertEqual(self.raw, train.split())
        counts = [Counter(y for _, y, _ in group) for group in self.raw]
        self.assertEqual(counts, [{0: 35, 1: 43, 2: 28}, {0: 12, 1: 14, 2: 10},
                                  {0: 12, 1: 14, 2: 10}])

    def test_normalization_uses_training_statistics(self):
        for column in zip(*(x for _, _, x in self.training)):
            self.assertAlmostEqual(fmean(column), 0)
            self.assertAlmostEqual(pstdev(column), 1)
        scaled = train.scale(self.raw[0], self.raw[0], self.raw[0])
        self.assertEqual(scaled, [self.training] * 3)

    def test_derivatives_match_central_differences(self):
        batch = self.training[::17]
        epsilon = 1e-5
        for linear, weights in [(True, [0.0]*42), (False, train.initial_weights())]:
            gradient = [0.0] * len(weights)
            train.evaluate(weights, batch, linear=linear, gradient=gradient)
            for i, expected in enumerate(gradient):
                plus, minus = weights.copy(), weights.copy()
                plus[i] += epsilon
                minus[i] -= epsilon
                upper = train.evaluate(plus, batch, linear=linear)["loss"]
                lower = train.evaluate(minus, batch, linear=linear)["loss"]
                self.assertAlmostEqual(expected, (upper-lower)/(2*epsilon), places=8)

    def test_softmax_stays_finite_for_extreme_scores(self):
        weights = [0.0]*42
        self.assertAlmostEqual(train.evaluate(weights, self.test, linear=True)["loss"], math.log(3))
        weights[13] = 1000
        metrics = train.evaluate(weights, self.test, linear=True)
        self.assertAlmostEqual(metrics["loss"], 1000 * 24 / 36)

    def test_plane_contains_start_and_momentum_end_and_matches_grid(self):
        paths = [train.fit(self.training, self.validation, beta)[0] for beta in (0, 0.9)]
        project, restore = train.plane(paths)
        for weights in (paths[1][0], paths[1][-1]):
            self.assertLess(math.dist(weights, restore(*project(weights))), 1e-10)
        for x, y in ((0, 40), (31, 14), (40, 29)):
            loss = train.evaluate(restore(x/40, y/40), self.training)["loss"]
            self.assertAlmostEqual(loss, self.saved["grid"][y][x])
        with self.assertRaises(ValueError):
            train.plane([[paths[0][0]], [paths[0][0]]])

    def test_histories_and_test_report(self):
        first, second = self.saved["runs"]
        self.assertEqual(first["history"][:2], second["history"][:2])
        self.assertNotEqual(first["history"][2], second["history"][2])
        test_targets = {row: target for row, target, _ in self.test}
        for run in self.saved["runs"]:
            history = run["history"]
            self.assertEqual(len(history), 101)
            self.assertLess(history[-1]["loss"], history[0]["loss"])
            for point in history:
                for key in ("accuracy", "valAccuracy", "x", "y"):
                    self.assertTrue(0 <= point[key] <= 1)
            test = run["test"]
            matrix = test["matrix"]
            self.assertEqual(list(map(sum, matrix)), [12, 14, 10])
            correct = sum(line[i] for i, line in enumerate(matrix))
            self.assertEqual(test["accuracy"], correct/36)
            self.assertEqual(len(test["errors"]), 36-correct)
            for error in test["errors"]:
                self.assertEqual(test_targets[error["row"]], error["actual"])
                self.assertNotEqual(error["actual"], error["predicted"])
                self.assertTrue(1/3 <= error["confidence"] <= 1)

    def test_saved_experiment_is_reproducible(self):
        def compare(a, b):
            if isinstance(a, dict):
                self.assertEqual(a.keys(), b.keys())
                for key in a:
                    compare(a[key], b[key])
            elif isinstance(a, list):
                self.assertEqual(len(a), len(b))
                for x, y in zip(a, b):
                    compare(x, y)
            elif isinstance(a, float):
                self.assertAlmostEqual(a, b, places=9)
            else:
                self.assertEqual(a, b)

        compare(train.experiment(), self.saved)
