"""Pure signal, geometry, planner and passive-node checks. No extra scenes."""

import unittest
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from blind.corridor import CAT, plan_probe, vertical_certificate
from blind.directed import K_ALONG, K_CROSS, K_DOWN, Directed, entered
from blind.feature import DEPTH, SIDE_LIMIT, feature
from blind.geometry import BOARD, bounds, rz
from blind.heading import BUDGET, DIRECTIONS, directions, footprint, wall_window
from blind.probe import Probe
from blind.tactile import InvalidTactile
from profiles.integrated import falling_preload
from profiles.interleaved import height_sites
from ros2.entry import EntryWatch, MeasuredSegment
from tests.test_touch import sample


def feedback(k, i, depth=0.64, force=(0.0, 0.0, 0.0)):
    f = feature(k)
    center = np.r_[0.0, 0.0, -depth] - f.Q @ f.tip
    return replace(sample(0.02 * i, f=force), p=center, R=f.Q.copy())


class DirectedChecks(unittest.TestCase):
    def test_sustained_bending_collapse(self):
        def row(moment, force=0.04):
            return SimpleNamespace(force=np.array([force, 0.0, 0.0]), moment=np.array([moment, 0.0, 0.0]))

        hist = []
        for m in [0.3, 1.9, 0.3, 2.0, 2.1, 2.2]:
            self.assertFalse(falling_preload(hist, row(m)))
        self.assertTrue(falling_preload(hist, row(0.6)))
        self.assertEqual(len(hist), 4)
        self.assertFalse(falling_preload([2.0, 2.1, 2.2], row(0.6, 0.15)))

        guard = MeasuredSegment(CAT[8], "N4", 0.0, DIRECTIONS[0])
        guard.entry_proof = {"stamp_s": 0.0}
        for i, m in enumerate([2.0, 2.1, 2.2, 0.6], 1):
            y = replace(feedback(8, i), moment=np.array([0.0, m, 0.0]))
            self.assertEqual(guard.sample(y), i < 4)
        self.assertEqual(guard.reason, "preload_collapse")
        self.assertFalse(guard.pivot())
        self.assertIsNone(guard.ep)

    def test_perimeter_fallback_has_new_sites(self):
        checks = list(height_sites(CAT[4], [], BOARD[2]))
        self.assertTrue(any(flag for q, flag in checks))
        self.assertEqual(len(checks), len({tuple(r.start) for r, flag in checks}))
        for r, flag in checks:
            self.assertEqual(r.cell, -1)
            self.assertGreaterEqual(r.plan.margin, 0.0)
            self.assertGreaterEqual(r.plan.certified_clearance_mm, 1.36)
            self.assertAlmostEqual(float(np.max(DIRECTIONS @ r.direction)), 1.0)

    def test_forecast_cannot_certify_an_unreachable_wall(self):
        from blind.policy import Policy
        from tests.test_v6 import sample as match

        t = Policy(CAT, 0).tracks[4]
        t.selected = m = match(2, 4)
        t.starts = [m.pose[:2]]
        t.points = [m.pose[:2] + [0.0, -16.0]]
        t0 = np.copy(t.points)
        for tool in CAT:
            self.assertGreater(len(footprint(tool.kind)), 2)
            valid, _ = wall_window(t, tool, m.pose[:2], DIRECTIONS[0], 2.0)
            self.assertFalse(valid)
            self.assertTrue(any(wall_window(t, tool, m.pose[:2], d, 29.0)[0] for d in DIRECTIONS))
            np.testing.assert_array_equal(t.points, t0)
            self.assertEqual(t.free, [])
        t.selected = None
        self.assertEqual(wall_window(t, CAT[7], m.pose[:2], DIRECTIONS[0], 2.0), (True, None))

    def test_feature_all_orientations(self):
        for t in CAT:
            cap = feature(t.kind)
            self.assertGreaterEqual(vertical_certificate(t.kind) - DEPTH, 2 * DEPTH)
            self.assertGreaterEqual(cap.gap, 3 * DEPTH)
            if len(t.tips) > 1:
                self.assertGreater(cap.other_shaft, 3 * DEPTH)
            seen = 0
            for i, v in enumerate(DIRECTIONS):
                a = Probe(4, bounds(4).mean(0), v, travel=9.0)
                if not plan_probe(t, a, [], BOARD[2], 4.0)[0]:
                    continue
                seen += 1
                self.assertEqual(a.plan.vertex, cap.index)
                np.testing.assert_allclose(a.plan.tip, cap.tip)
                self.assertAlmostEqual(a.tilt, cap.tilt)
                np.testing.assert_allclose(a.plan.R, rz(i * np.pi / 8) @ cap.Q, atol=1.0e-10)
                self.assertAlmostEqual(a.plan.R[:2, 2] @ v, np.sin(cap.tilt))
                self.assertAlmostEqual(np.min((t.rim - cap.tip) @ a.plan.R[2]), 0.0)
            self.assertGreaterEqual(seen, 3)

    def test_slide_ranking_and_novelty(self):
        def metrics(path, s, novel, budget):
            self.assertEqual(path.shape, (16, 12, 2))
            self.assertEqual(budget, BUDGET)
            self.assertFalse(novel[0, 0])
            self.assertTrue(novel[8, 0])
            out = np.zeros((16, 4))
            out[[4, 8], 2] = 7.0
            return out

        track = SimpleNamespace(
            cell=4, posterior=SimpleNamespace(slide_metrics=metrics), points=[[82.75, 84.0]], pockets=[]
        )
        opts = list(directions(track, np.array([82.0, 84.0]), DIRECTIONS[4]))
        self.assertEqual(opts[0][1]["deg"], 90.0)
        self.assertEqual(opts[1][1]["deg"], 180.0)
        self.assertEqual(len(opts), 16)

    def test_bounded_admittance(self):
        self.assertGreater(K_ALONG, K_CROSS)
        self.assertGreater(K_CROSS, K_DOWN)
        a = Probe(4, bounds(4).mean(0), DIRECTIONS[0], depth=DEPTH)
        ctl = Directed(a, CAT[7], 0.0, 0.02)
        for i in range(50):
            old = ctl.offset
            step = ctl.increment(feedback(7, i, force=(-0.23, 0.23, 0.0)), 0.03, True)
            self.assertLessEqual(abs(old - ctl.offset), 0.0110001)
            self.assertLessEqual(step, 0.03)
            self.assertGreaterEqual(step, 0.0)
            self.assertLessEqual(abs(ctl.offset), SIDE_LIMIT)
        self.assertGreater(ctl.offset, 10 * abs(ctl.deflection))
        self.assertEqual(ctl.cross[2], 0.0)
        self.assertEqual(ctl.along[2], 0.0)

    def test_board_is_not_a_wall(self):
        w = EntryWatch(CAT[8], 0.0, DIRECTIONS[0], 0.0)
        for i in range(1, 6):
            h = feedback(8, i, 0.0, force=(0.0, 0.0, 0.3))
            self.assertFalse(entered(h, CAT[8], 0.0))
            self.assertFalse(w.sample(h))
        with self.assertRaises(InvalidTactile):
            w.proof(DIRECTIONS[0])
        w.search()
        for i in range(6, 10):
            self.assertEqual(w.sample(feedback(8, i)), i == 9)
        self.assertEqual(w.proof(DIRECTIONS[0])["phase"], "ENTRY_SEARCH")
        with self.assertRaises(InvalidTactile):
            w.proof(DIRECTIONS[8])
        guard = MeasuredSegment(CAT[8], "N4", 0.0, DIRECTIONS[0])
        guard.entry_proof = w.proof(DIRECTIONS[0])
        for i in range(10, 17):
            self.assertTrue(guard.sample(feedback(8, i, force=(-0.19 if i >= 12 else 0.0, 0.0, 0.0))))
        self.assertIsNotNone(guard.bracket)
        self.assertFalse(guard.pivot())
        self.assertEqual(guard.reason, "short_wall_hold")
        w.sample(feedback(8, 10, force=(0.13, 0.0, 0.0)))
        with self.assertRaises(InvalidTactile):
            w.proof(DIRECTIONS[0])

    def test_bad_heading_and_stale_observation(self):
        with self.assertRaises(InvalidTactile):
            EntryWatch(CAT[0], 0.0, np.array([0.6, 0.8]), 0.0)
        w = EntryWatch(CAT[0], 0.0, DIRECTIONS[0], 0.0)
        with self.assertRaises(InvalidTactile):
            w.sample(feedback(0, 4))
        w = EntryWatch(CAT[0], 0.0, DIRECTIONS[0], 0.0)
        with self.assertRaises(InvalidTactile):
            w.sample(replace(feedback(0, 1), R=feature(0).Q @ rz(0.13)))

    def test_exact_half_turn_rejected_before_probe(self):
        # The two shortest rotations to a half-turn can choose opposite wrist
        # branches. A rejected ray must leave the fixed physical cap unchanged.
        t = CAT[0]
        for eps in [-1.0e-13, 0.0, 1.0e-13]:
            v = rz(np.deg2rad(225.0) + eps)[:2, 0]
            a = Probe(8, np.array([144.0, 30.0]), v, travel=9.0)
            self.assertFalse(plan_probe(t, a, [], BOARD[2], 3.0)[0])
            self.assertIsNone(a.plan)
