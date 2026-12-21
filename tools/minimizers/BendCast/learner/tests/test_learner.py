"""Unit tests use synthetic road geometries and an independent scalar oracle."""

from __future__ import annotations

import unittest

import numpy as np
import shapely

from learner import BendCast
from learner.features import make_features
from learner.geometry import first_departure, make_route
from learner.survival import observation


def scalar(road, trace):
    lane = shapely.LineString(road).buffer(-5.0, single_sided=True)
    for tick, (x, y) in enumerate(trace):
        car = shapely.box(x - 1, y - 1, x + 1, y + 1)
        if car.difference(lane).area / car.area > 0.5:
            dist = [np.linalg.norm(p - (x, y)) for p in road]
            return int(np.argmin(dist)), tick
    return -1, -1


class GeometryTests(unittest.TestCase):
    def test_right_lane_strict_half_and_closest_tie(self):
        road = np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]])
        t = np.array([[5, -2.5], [6, 0], [8, -5], [15, -5.1], [18, 3]])
        self.assertEqual(first_departure(road, t[:3]), (-1, -1))
        self.assertEqual(first_departure(road, t), (1, 3))
        self.assertEqual(first_departure(road[::-1], t), (1, 0))

    def test_earliest_hit_across_chunks(self):
        road = np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]])
        t = np.tile([10.0, -2.5], (700, 1))
        t[258] = [19.0, 2]
        t[530] = [1.0, -6]
        self.assertEqual(first_departure(road, t), (2, 258))

    def test_matches_scalar_oracle_on_curved_routes(self):
        rng = np.random.default_rng(55)
        for _ in range(30):
            x = np.arange(0, 101, 3)
            y = 9 * np.sin(x / rng.uniform(10, 25))
            road = np.column_stack((x, y))
            t = road[1:-1].copy()
            t[:, 1] += rng.normal(-2.5, 1.5, len(t))
            self.assertEqual(first_departure(road, t), scalar(road, t))

    def test_global_translation_and_rotation(self):
        a = np.array([[0.0, 0], [4, 1], [4, 1], [10, 4], [22, 6], [60, 1]])
        b = a @ np.array([[0, -1], [1, 0]]) + [30.0, 45.0]
        r1, r2 = make_route(a), make_route(b)
        np.testing.assert_array_equal(r1.source, [0, 1, 3, 4, 5])
        s1, x1 = make_features(r1)
        s2, x2 = make_features(r2)
        np.testing.assert_allclose(s1, s2, atol=1e-7)
        np.testing.assert_allclose(x1, x2, atol=1e-6)

    def test_event_censoring_and_boundary_side(self):
        route = make_route([(x, 0.0) for x in range(120)])
        for side, y in enumerate([0.1, -5.1]):
            t = np.array([[2.0, -2.5], [24.0, y], [80.0, -2.5]])
            record = observation(route, t, 24, 1)
            self.assertLess(len(record.x), 15)
            self.assertGreater(record.event[:, side].sum(), 0.98)
            self.assertEqual(record.event[:, 1 - side].sum(), 0.0)
            self.assertTrue((np.diff(record.exposure) <= 0).all())
            self.assertTrue((record.event.sum(axis=1) <= record.exposure).all())
            # Future observations must not enter the auxiliary supervision.
            t[-1] = [2000, 2000]
            second = observation(route, t, 24, 1)
            np.testing.assert_array_equal(second.motion, record.motion)


class LearnerTests(unittest.TestCase):
    straight = ((0.0, 0), (30, 0), (90, 0))
    corner = ((0.0, 0), (20, 0), (20, 0), (60, 0), (60, 50))

    @classmethod
    def samples(cls):
        for i in range(24):
            yield cls.straight, [(5.0, -2.5), (38.0, -2.5)], False
            road = [(0, 0), (60 + i * 0.1, 0), (60 + i * 0.1, 40)]
            yield road, [(5.0, -2.5), (65.0 + i * 0.1, -2.0)], True

    def test_empty_and_constant_streams(self):
        for examples in (
            [],
            [(self.straight, [], True)],
            [(self.straight, [(10, -2)], False)] * 40,
            [(self.straight, [(10, 4)], True)] * 40,
        ):
            engine = BendCast().fit(iter(examples))
            self.assertEqual(engine.report.mode, "geometric")
            self.assertEqual(engine.predict(self.straight), -1)
            self.assertEqual(engine.predict(self.corner), 3)

    def test_mislabeled_flags_and_empty_traces(self):
        negative = (self.straight, [(10, -2)], True)
        positive = (self.straight, [(10, 1)], False)
        empty = (self.straight, [], True)
        result = BendCast().fit([negative, positive, empty]).report
        self.assertEqual(
            (result.seen, result.used, result.departures, result.flag_disagreements),
            (3, 2, 1, 2),
        )

    def test_inference_and_reinitialization(self):
        a = BendCast().fit(self.samples())
        b = BendCast().fit(self.samples())
        self.assertEqual(a.report.mode, "learned")
        self.assertEqual(a.report.departures, 24)
        self.assertEqual(a.report.seen, 48)
        for r in [
            self.straight,
            self.corner,
            [(0.0, 0), (1.0, 0)],
            [(1.0, 2), (1.0, 2)],
        ]:
            with self.subTest(road=r):
                self.assertEqual(a.explain(r), b.explain(r))
                point = a.predict(r)
                self.assertIs(type(point), int)
                self.assertTrue(-1 <= point < len(r))
        self.assertGreater(a.explain(self.corner).risk, a.explain(self.straight).risk)
        a.fit([])
        self.assertEqual(a.report.mode, "geometric")
        self.assertIsNone(a.explain(self.corner).risk)

    def test_invalid_and_degenerate(self):
        engine = BendCast()
        for road in ([], [(0, 0)], [(0, 0)] * 3):
            self.assertEqual(engine.predict(road), -1)
        for road in ([(0, 0), (np.nan, 2)], [[1.0, 2, 3]], [(0, 1), (2, np.inf)]):
            with self.assertRaises(ValueError):
                engine.predict(road)
        for threshold in (0, 1, np.nan):
            with self.assertRaises(ValueError):
                BendCast(threshold=threshold)

    def test_dense_and_sparse_roads_keep_bounded_grids(self):
        r = make_route([(0.0, 1), (1e7, 0), (5.0, 20)])
        grid, features = make_features(r)
        self.assertLessEqual(len(grid), 512)
        self.assertTrue(np.isfinite(features).all())


if __name__ == "__main__":
    unittest.main()
