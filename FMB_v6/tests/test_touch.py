"""Signal-level and state-machine invariants. No scene or experiment launched."""

import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from blind.contact import Episode
from blind.frontend import axial_reserve, rim_trigger, round_cluster
from blind.packet import POINTS
from blind.tactile import REGIONS, InvalidTactile, Reading, marker_quality, patch_warning
from blind.unload import Separation, grasp_point, grip
from profiles.compliant import relax_axis
from ros2.grip_height import HeightCheck
from ros2.pose_planning_node_realtime_contact_line_v2 import Estimator
from ros2.tac3d import Calibration
from ros2.withdrawal import Withdrawal

D = np.array([1.0, 0.0])
T = SimpleNamespace(rim=np.array([[0.0, 0.0, 0.0]]))


def sample(t, x=0.0, z=-0.55, f=(0.0, 0.0, 0.0)):
    return Reading(
        t,
        np.array([x, 0.0, z]),
        np.eye(3),
        np.asarray(f),
        np.zeros(3),
        0.019,
        np.full(2, 0.7),
        0.04,
        np.full(2, 390),
        np.zeros(6),
    )


def gate():
    start = sample(0.0, f=(-0.22, 0.0, 0.08))
    ep = SimpleNamespace(failure="", frames=[start], origin=np.zeros(3))
    return Withdrawal(
        SimpleNamespace(ep=ep, closed=False, reason="", tool=T, plane=0.0, d=D, last=0.0, phase="N4")
    )


class TouchInvariants(unittest.TestCase):
    def test_multiple_round_tips_use_early_stop(self):
        t = np.arange(40) * (2 * np.pi / 40)
        circle = 8.0 * np.column_stack((np.cos(t), np.sin(t)))
        self.assertTrue(round_cluster(SimpleNamespace(tips=[circle, circle + [18, 0]])))
        self.assertFalse(round_cluster(SimpleNamespace(tips=[circle])))
        self.assertFalse(round_cluster(SimpleNamespace(tips=[circle, circle * [1.2, 1]])))
        self.assertFalse(round_cluster(SimpleNamespace(tips=[circle, circle[::10]])))
        self.assertFalse(rim_trigger(sample(0, f=(0.17, 0.0, 0.0)), True))
        self.assertTrue(rim_trigger(sample(0, f=(0.182, 0.0, 0.0)), True))
        self.assertTrue(rim_trigger(sample(0, f=(0.17, 0.0, 0.143)), True))
        self.assertFalse(rim_trigger(sample(0, f=(0.182, 0.0, 0.0))))

    def test_signed_flank_reserve_in_tool_frame(self):
        tool = SimpleNamespace(h=np.array([1.0, -3.0, 40.0]))
        R = Rotation.from_euler("ZY", [1.32, 0.47]).as_matrix()
        p = np.array([515.1, -28.3, 332.7])
        point = p + R @ np.array([11.2, 8.6, -39.48])
        heights = [-0.08, 0.06, 0.0]
        history = [replace(sample(j / 50.0), R=R, p=p + R[:, 2] * dz) for j, dz in enumerate(heights)]
        self.assertAlmostEqual(axial_reserve(tool, history, point), 0.46)
        self.assertAlmostEqual(axial_reserve(tool, history, point - R[:, 2]), -0.54)
        with self.assertRaises(InvalidTactile):
            axial_reserve(tool, history[:-1], point)
        with self.assertRaises(InvalidTactile):
            axial_reserve(tool, history, point * np.nan)

    def test_spatial_loss_despite_aggregate_count(self):
        mask = np.ones((2, 400), bool)
        mask[0, REGIONS[0, 0]] = False
        self.assertGreater(mask[0].sum(), 260)
        floor, mismatch = marker_quality(REGIONS, mask, mask, np.zeros_like(POINTS))
        self.assertEqual((floor, mismatch), (0.0, 0.0))
        self.assertTrue(patch_warning(replace(sample(0), patch_floor=floor)))

    def test_signed_difference_excludes_missing(self):
        disp = np.zeros_like(POINTS)
        disp[:, :, 0] = np.array([0.014, -0.014])[:, None]
        valid = np.ones((2, 400), bool)
        valid[0, 4] = False
        disp[0, 4] = 10.0
        _, diff = marker_quality(REGIONS, valid, valid, disp)
        self.assertAlmostEqual(diff, 0.028)
        self.assertTrue(patch_warning(replace(sample(0), differential=diff)))

    def test_material_point_uses_measured_grip(self):
        y = sample(0.0)
        g = np.array([-1.0, 2.0, 5.0])
        U = Rotation.from_euler("xyz", [0.04, 0.07, -0.08]).as_matrix()
        G = Rotation.from_euler("xyz", [0.45, 0.37, -0.2]).as_matrix()
        t = np.array([0.03, -0.01, 0.1])
        p = np.array([2.0, -4.0, -40.0])
        y = replace(y, p=g + G @ t, R=G @ U, relative=np.r_[t, Rotation.from_matrix(U).as_rotvec()])
        rec, B = grip(y)
        np.testing.assert_allclose(rec, g, atol=1e-10)
        np.testing.assert_allclose(B, G, atol=1e-10)
        np.testing.assert_allclose(y.transform(p), rec + B @ grasp_point(y.relative, p), atol=1e-10)

    def test_stalled_material_is_not_progress(self):
        m = Separation(sample(0.0), D, np.zeros(3), T)
        for i in range(1, 7):
            y = replace(sample(0.02 * i, f=(0.028 * i, 0.0, 0.0)), relative=np.r_[0.045 * i, np.zeros(5)])
            m.advance(y)
        self.assertEqual(m.exit_mm, 0.0)
        self.assertGreater(m.max_lag, 0.25)
        self.assertEqual(m.first_warning, "return_stall")
        self.assertIsNone(m.proven)

    def test_no_pull_after_reversal(self):
        f = np.array([-0.3, 0.05, 0.05])
        delta = np.array([-0.5, 0.06, 0.03])
        self.assertLess(relax_axis(delta, f, D, False) @ D, -0.9)
        self.assertAlmostEqual(relax_axis(delta, f, D, True) @ D, 0.0)
        self.assertAlmostEqual(relax_axis(-delta, -f, D, False) @ D, 0.0)
        self.assertEqual(gate().update(sample(0.02, f=(0.16, 0.0, 0.02))), "reverse_load")

    def test_withdrawal_needs_both_following_and_height(self):
        w = gate()
        for i in range(1, 11):
            self.assertIsNone(w.update(sample(0.02 * i, -0.014 * i)))
        self.assertIsNotNone(w.evidence()["material_following"])
        self.assertFalse(w.clear)
        for i in range(11, 14):
            self.assertIsNone(w.update(sample(0.02 * i, -0.14, 1.9)))
        self.assertTrue(w.clear)
        self.assertEqual(w.update(sample(0.28, -0.14, 1.40)), "lost_clearance")
        self.assertEqual(gate().update(sample(0.02, z=2.0)), "lift_without_separation")
        self.assertEqual(gate().update(sample(0.2)), "withdrawal_timeout")

    def test_point_jump_vetoes_window(self):
        seed = dict(
            poly=np.zeros((3, 3)), p=np.array([0.0, 0.0, -0.55]), t=np.array([0.0, 1.0, 0.0]), width=0.1
        )
        ep = Episode(T, 0.0, seed)
        y = sample(0.02, f=(-0.24, 0.0, 0.05))
        self.assertTrue(ep.push(y))
        self.assertFalse(ep.push(replace(y, stamp=0.04, p=y.p + [0.11, 0.0, 0.0])))
        self.assertEqual(ep.failure, "support_innovation")
        self.assertFalse(ep.push(replace(y, stamp=0.06)))
        self.assertEqual(len(ep.frames), 0)  # two pre-fault samples are also quarantined

    def test_same_grasp_height_requires_unloaded_return(self):
        for z, ok in ((0.01, True), (0.19, False)):
            h = HeightCheck(T, 0.0)
            with self.assertRaises(InvalidTactile):
                h.retreat()
            for i in range(4):
                self.assertIsNone(h.sample(sample(i * 0.02, z=z, f=(0.0, 0.0, 0.27))))
            h.retreat()
            for i in range(4, 6):
                self.assertIsNone(h.sample(sample(i * 0.02, z=2.0)))
            self.assertEqual(h.sample(sample(0.12, z=2.0))["valid"], ok)

    def test_new_grasp_cannot_inherit_without_check(self):
        c = Calibration.load(Path(__file__).resolve().parents[1] / "configs/tac3d.example.json")
        node = Estimator(c, method="gravity")
        self.assertEqual(node.command(dict(op="regrasp", tool="star"))["status"], "invalid")
        node.decoder = SimpleNamespace(ready=True)
        node.survey = dict(valid=True, datum_mm=0.0)
        self.assertEqual(node.command(dict(op="park"))["status"], "fixture_parked")
        self.assertEqual(node.command(dict(op="regrasp", tool="ao"))["status"], "collect_free")
        node.decoder.ready = True
        status = node.command(dict(op="seek", stage="N4", session="no_check"))
        self.assertEqual(status["reason"], "same_grasp_height_required")
        self.assertIsNone(node.survey)
        self.assertIsNone(node.parked)


if __name__ == "__main__":
    unittest.main()
