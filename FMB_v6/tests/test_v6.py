"""Pure control/software invariants. No physics, maps from runs or challenge seeds."""

import pickle
import unittest

import numpy as np

from blind.contact import Result
from blind.corridor import CAT, block, height, insertion_clearance, plan_probe, separates, solid
from blind.geometry import BOARD, bounds, rz
from blind.lookahead import layers, variants
from blind.motion import GuardStop
from blind.policy import Match, Policy, arbitration
from blind.probe import Probe, Response
from profiles.interleaved import NO_CANDIDATE, plan, subdivisions, update
from tools.guarded_run import files
from tools.v6_run import SETTINGS


def policy():
    return Policy(CAT, SETTINGS["policy_seed"])


def sample(k, c):
    n = len(CAT[k].tips)
    pose = np.r_[bounds(c).mean(0), 0.0]
    return Match(
        c, k, pose, 0.99, 0.1, np.diag([0.01, 0.01, 0.0001]), np.full(n, 8), n * 8, 0.09, 0.99, 0.99, True
    )


def insert_fixture(p, k, c):
    t = p.tracks[c]
    m = sample(k, c)
    t.points = [
        m.pose[:2] + q for tip in CAT[k].holes for q in tip[np.linspace(0, len(tip) - 1, 8, dtype=int)]
    ]
    t.matches[k] = m
    t.selected = m
    return m


class ControlInvariants(unittest.TestCase):
    def test_isolation(self):
        x = files()
        self.assertNotIn("assets/plant.npz", x)
        self.assertFalse(any(f.startswith("sim/") for f in x))
        self.assertEqual(len(set(x.values())), len(x))
        self.assertEqual(set(SETTINGS), {"policy_seed", "raw", "budget"})

    def test_v6_arbitration(self):
        a = arbitration(1.2, 0.7, 0.25, 0.83, 0.09, False, 3)
        np.testing.assert_allclose(
            a, (1 - np.exp(-1.2), (1 - np.exp(-0.7)) * 0.65 + 0.3, (8 * 0.83 + 0.09) * 0.8 / 1.48)
        )
        self.assertEqual(arbitration(None, None, 0, 0, 0, True, 0), (0.0, 0.0, 0.0))

    def test_release_before_whole_map(self):
        p = policy()
        m = insert_fixture(p, 7, 4)
        d = p.next()
        self.assertEqual(d.scope, "assembly")
        self.assertEqual(d.record["ready"], 1)
        self.assertEqual(len(p.design.visited), 0)
        self.assertEqual(d.match.kind, 7)
        self.assertGreater(len(d.variant.lookahead["examined"]), 0)
        p.release(m, d.variant.obstacle)
        p = pickle.loads(pickle.dumps(p))
        self.assertEqual(p.current_kind, 0)
        u = p.next()
        self.assertNotEqual(u.probe.cell, 4)
        self.assertEqual(u.record["held"], 0)
        self.assertGreater(u.probe.plan.height, 75)
        self.assertEqual(p.locked, {4: 7})

    def test_subdivision_after_exhaustion_only(self):
        p = policy()
        self.assertEqual(list(subdivisions(p)), [])
        a = pickle.loads(pickle.dumps(p)).next()
        _, b = plan(p)
        self.assertEqual(a.record, b.record)
        np.testing.assert_equal(a.probe.start, b.probe.start)
        # A purely geometric fixture. Every coarse site was already visited.
        p = policy()
        p.locked = {c: c for c in range(9) if c != 4}
        t = p.tracks[4]
        for x in p.grid[p.gridcell == 4]:
            t.actions.append(Probe(4, x, np.array([1.0, 0.0])))
        q = Probe(4, np.array([84.0, 84.0]), np.array([1.0, 0.0]))
        r = Response(q, kind="obstructed_descent", max_depth=0.4)
        r.withdrawal = dict(clear=True, alert=True)
        update(p, r, "global")
        self.assertFalse(hasattr(t, "descent_hints"))
        r.withdrawal["alert"] = False
        update(p, r, "global")
        self.assertEqual(len(t.descent_hints), 1)
        with self.assertRaisesRegex(GuardStop, NO_CANDIDATE):
            p.next()
        before = p.grid, p.gridcell
        p, action = plan(p)
        self.assertIs(p.grid, before[0])
        self.assertIs(p.gridcell, before[1])
        self.assertEqual(action.scope, "global")
        self.assertEqual(action.probe.cell, 4)
        self.assertEqual(action.record["global_design"]["grid_pitch_mm"], 4.0)
        self.assertTrue(action.record["global_design"]["near_descent"])
        self.assertIsNotNone(action.probe.plan)
        self.assertEqual((p.all_steps, t.starts, t.points, t.free), (1, [], [], []))
        self.assertIsNone(p.design)

    def test_full_path(self):
        m = sample(7, 4)
        o = block(m, rz(0.0))
        parts = solid(7)
        self.assertGreater(height(CAT[3], [o]), 85.0)
        x = o.h - [65.0, 0.0, -15.0]
        for h in (x, x + [130.0, 0.0, 0.0]):
            self.assertGreater(separates(parts, h, np.eye(3), [o], (1.0, 0.0), 0)[1], 0)
        safe, _ = separates(parts, x, np.eye(3), [o], (1.0, 0.0), 130.0)
        self.assertTrue(0 < safe < 65)
        self.assertLess(insertion_clearance(CAT[1], m.pose[:2], np.eye(3), [o]), 0.0)
        self.assertFalse(variants(sample(1, 4), [o], BOARD[2]))
        self.assertEqual(len(layers([o])), 1)

    def test_local_reconstruction(self):
        p = policy()
        t = p.tracks[4]
        m = sample(7, 4)
        t.phase = 0.25
        for i in [0, 20, 45, 65, 88]:
            site = CAT[7].holes[0][i] + m.pose[:2]
            d = site - m.pose[:2]
            d = d / np.linalg.norm(d)
            q = Probe(4, m.pose[:2], d)
            y = Result(
                accepted=True,
                model="point",
                rank=3,
                point=BOARD + np.r_[site, 0.0],
                sigma=0.13,
                force=np.r_[-d, 0.0],
            )
            r = Response(q, result=y, kind="rim", free=list(np.linspace(m.pose[:2], site - 3 * d, 6)))
            r.withdrawal = {"clear": True, "alert": False}
            self.assertTrue(p.update(r, "local"))
        a = p.next()
        self.assertIsNotNone(a.probe)
        self.assertIsNotNone(a.record["local_score"])
        self.assertIsNotNone(a.probe.plan)

    def test_hand_geometry(self):
        for t in CAT:
            a = Probe(4, bounds(4).mean(0), np.array([1.0, 0.0]), depth=0.9, travel=10.0)
            ok, _ = plan_probe(t, a, [], BOARD[2], 4.0)
            self.assertTrue(ok)
            self.assertAlmostEqual(float(np.min((t.rim - a.plan.tip) @ a.plan.R[2])), 0.0)
            self.assertTrue(variants(sample(t.kind, 4), [], BOARD[2]))


if __name__ == "__main__":
    unittest.main()
