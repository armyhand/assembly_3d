"""Fit a closed support while monitoring a stationary, unloaded grasp.

The child has no ROS or actuator channels. Only the parent can publish an
estimate, after continuing bilateral measurements and an explicit commit.
The synchronous file reader uses Estimator directly and has no wall clock.
"""

import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from blind.tactile import Reading
from ros2.pose_planning_node_realtime_contact_line_v2 import Estimator, estimate_message

MIN_HOLD = 10
MAX_WAIT = 0.50


def _worker_ready():
    return not set(sys.modules).intersection({"rclpy", "pxr", "sim", "omni", "isaacsim", "isaaclab"})


def _fit(session, epoch, segment):
    if not _worker_ready():
        raise RuntimeError("unexpected worker imports")
    start = time.monotonic()
    result = estimate_message(session, segment, True, "gravity")
    return epoch, result, (time.monotonic() - start) * 1000.0


@dataclass
class Monitor:
    ref: Reading
    samples: int = 0
    peak_mm: float = 0.0
    peak_deg: float = 0.0
    peak_gap_s: float = 0.0
    previous: float = 0.0

    def add(self, y):
        dt = y.stamp - (self.previous if self.samples else self.ref.stamp)
        dp = float(np.linalg.norm(y.p - self.ref.p))
        dr = float(np.rad2deg(Rotation.from_matrix(y.R @ self.ref.R.T).magnitude()))
        if not 0 < dt <= 0.035:
            return "irregular_fit_measurements"
        if y.stamp - self.ref.stamp >= MAX_WAIT:
            return "fit_timeout"
        if not (dp < 0.18 and dr < 0.40):
            return "moved_during_fit"
        self.peak_mm = max(self.peak_mm, dp)
        self.peak_deg = max(self.peak_deg, dr)
        self.peak_gap_s = max(self.peak_gap_s, dt)
        self.previous = y.stamp
        self.samples += 1
        return None

    def evidence(self):
        return dict(
            samples=self.samples,
            from_s=self.ref.stamp,
            until_s=self.previous,
            peak_interval_ms=1000 * self.peak_gap_s,
            peak_shift_mm=self.peak_mm,
            peak_rotation_deg=self.peak_deg,
        )


class BackgroundEstimator(Estimator):
    """Gravity mode for the two passive live transports, at 50 Hz."""

    def __init__(self, calibration, *, executor=None):
        super().__init__(calibration, method="gravity")
        self.free = self.monitor = self.future = self.solved = None
        self.owns_pool = executor is None
        self.pool = executor
        if self.owns_pool:
            self.pool = ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn"))
            try:
                if not self.pool.submit(_worker_ready).result(timeout=15):
                    raise RuntimeError("fit worker is not isolated")
            except BaseException:
                self.pool.shutdown(cancel_futures=True)
                raise

    def close(self):
        super().close()
        if self.owns_pool:
            self.pool.shutdown(cancel_futures=True)

    def _discard(self):
        # A running solve may be uncancellable. No callbacks hold a reference
        # to this estimator. Its detached result can never enter a new session.
        if self.future is not None:
            self.future.cancel()
        self.free = self.monitor = self.future = self.solved = None

    def abort(self, reason):
        self._discard()
        return super().abort(reason)

    def deadline(self, now):
        reason = super().deadline(now)
        if reason is None and self.monitor and now - self.monitor.ref.stamp >= MAX_WAIT:
            return "fit_timeout"
        return reason

    def _command(self, msg, *, now=None):
        op = msg.get("op") if isinstance(msg, dict) else None
        if op not in ("commit", "prepare_fit"):
            return super()._command(msg, now=now)
        if self.pending is None or msg.get("session") != self.session:
            return self.abort("no_matching_withdrawal")
        if now is None or self.last_seen is None:
            return self.abort("missing_live_clock")
        fail = self.deadline(now)
        if fail or now - self.last_seen >= self.c.age:
            return self.abort(fail or "stale_before_command")
        if not self.pending.clear or self.free is None or self.free.stamp != self.last_seen:
            return self.abort("insufficient_clearance")
        if op == "prepare_fit":
            if self.monitor or self.pending.unsolved is None:
                return self.abort("repeated_fit")
            self.monitor = Monitor(self.free)
            self.future = self.pool.submit(_fit, self.session, self.epoch, self.pending.unsolved)
            return self.status("fitting", required=MIN_HOLD)
        # No waiting and no fallback to a synchronous solve in the callback.
        if self.solved is None or not self.monitor or self.monitor.previous != self.last_seen:
            return self.abort("fit_not_confirmed")
        self.pending.candidate = dict(self.solved, hold=self.monitor.evidence())
        self.pending.unsolved = None
        self._discard()
        return super()._command(msg, now=now)

    def after_withdrawal_sample(self, y):
        notice = super().after_withdrawal_sample(y)
        self.free = y if self.pending.clear else None
        if self.monitor is None:
            return notice
        reason = self.monitor.add(y)
        if reason:
            return self.abort(reason)
        if self.solved is not None or not self.future.done():
            return None
        if self.future.cancelled() or self.future.exception() is not None:
            return self.abort("fit_failed")
        if self.monitor.samples < MIN_HOLD:
            return None
        epoch, result, ms = self.future.result()
        seg = self.pending.unsolved
        if not (
            epoch == self.epoch
            and result["session"] == self.session
            and result["status"] == "final"
            and result["stage"] == seg.phase
            and result["sample_time"] == seg.last
            and result["method"] == self.method
        ):
            return self.abort("mismatched_fit")
        self.solved = dict(result, epoch=epoch, solved_after_clear=True, worker_ms=ms)
        return self.status("fit_ready", hold=self.monitor.evidence())
