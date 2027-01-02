"""Passive, source-timestamped alternative to the original unstamped seven topics.

Inputs are only the encoder-derived tool pose and the two *tactile* planes.
Each pad supplies point IDs, local positions, displacements and, in taxel mode,
per-marker loads. The optional linear law requires a separate bench calibration.
This module never commands a drive. Source clocks are synchronized system time.
"""

import json
import time
from collections import deque
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ros2.tac3d import Calibration, TactileClouds, pose_array, require
from ros2.withdrawal import ACQUIRE_S, POST_CLEAR_S
from tools.journal import encode

XYZ = ("x", "y", "z")
DISP = ("dx", "dy", "dz")
LOAD = ("fx", "fy", "fz")
NS = 1_000_000_000


class Instrument:
    def __init__(self, data, live=False):
        c = self.c = Calibration(data)
        d = data["stamped"]
        require(c.p == c.d == 1000 and abs(c.f) == 1, "stamped wire units must be metres and newtons")
        require(d["clock"] == "system_utc", "common acquisition clock required")
        require(isinstance(d["pads"], list) and len(d["pads"]) == 2, "two pad frames required")
        self.frames = [d["base"], *d["pads"]]
        require(
            all(isinstance(f, str) and f.strip() == f and f for f in self.frames)
            and len(set(self.frames)) == 3,
            "three distinct frame names required",
        )
        self.law = d["load_source"]
        require(self.law in ("taxels", "calibrated_displacement"), "unknown tactile load source")
        hz = float(d["sampling_hz"])
        self.period = NS / hz if hz > 0 else 0
        self.max_bracket = float(d["max_pose_bracket_ms"]) * 1.0e6
        self.clock_limit = float(d["clock_drift_ms"]) * 1.0e6
        require(
            0 < self.period < c.stale * NS and 0 < c.skew * NS < self.period * 0.5,
            "pad skew must be below half a period",
        )
        require(
            0 < self.max_bracket <= c.age * NS and 0 < self.clock_limit <= c.skew * NS,
            "invalid bracket or clock limit",
        )
        self.stiffness = self.zero = None
        if self.law == "calibrated_displacement":
            require(c.f == 1, "displacement law returns force on the gel")
            K = np.asarray(d["stiffness_N_per_mm_per_marker"], float)
            b = np.asarray(d["zero_displacement_mm"], float)
            require(
                K.shape in ((2, 3, 3), (2, c.n, 3, 3)) and np.isfinite(K).all(), "invalid pad stiffness"
            )
            require(
                np.allclose(K, K.swapaxes(-1, -2), rtol=0.0, atol=1.0e-10)
                and np.all(np.linalg.eigvalsh(K) > 0),
                "expected symmetric positive definite pad stiffness",
            )
            require(
                b.shape in ((2, 3), (2, c.n, 3)) and np.isfinite(b).all(), "invalid undisturbed pad offsets"
            )
            self.stiffness = K if K.ndim == 4 else K[:, None, :, :]
            self.zero = (b if b.ndim == 3 else b[:, None, :]) * 0.001
            if live:
                require(d.get("displacement_law_confirmed") is True, "uncalibrated displacement law")
        if live:
            require(
                c.confirmed and d.get("clock_and_frames_confirmed") is True,
                "confirm timing, axes, units, marker IDs and grasp calibration first",
            )

    @classmethod
    def load(cls, path, live=False):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")), live)


def acquisition(msg, frame):
    require(msg.header.frame_id == frame, "incorrect_frame")
    s = msg.header.stamp
    require(0 <= s.nanosec < NS and s.sec >= 0, "invalid_source_stamp")
    stamp = s.sec * NS + s.nanosec
    require(stamp > 0, "missing_source_stamp")
    return stamp


def unpack(msg, instrument, side):
    """PointCloud2 with row padding, endianness and arbitrary field order.

    Position and displacement fields are metres in the named sensor frame. The
    data have exactly one sample per ID. Missing, NaN and duplicate IDs veto the
    frame rather than carrying a previous contact into a new window.
    """
    c = instrument.c
    have_forces = instrument.law == "taxels"
    expected = {"id", *XYZ, *DISP, *(LOAD if have_forces else ())}
    w, h, step, row = msg.width, msg.height, msg.point_step, msg.row_step
    require(msg.is_dense and w > 0 and h > 0 and w * h == c.n, "incomplete_pad")
    require(
        0 < step <= 256 and w * step <= row <= w * step + 4096 and len(msg.data) == row * h,
        "bad_pad_stride",
    )
    require(
        {f.name for f in msg.fields} == expected and len(msg.fields) == len(expected), "wrong_marker_fields"
    )
    formats = []
    names = []
    offsets = []
    used = set()
    endian = ">" if msg.is_bigendian else "<"
    for f in msg.fields:
        require(
            f.count == 1 and (f.datatype == 6 if f.name == "id" else f.datatype in (7, 8)), "bad_field_type"
        )
        width = 8 if f.datatype == 8 else 4
        require(0 <= f.offset <= step - width, "bad_field_range")
        span = set(range(f.offset, f.offset + width))
        require(not used.intersection(span), "overlapping_fields")
        used.update(span)
        names.append(f.name)
        offsets.append(f.offset)
        formats.append(endian + {6: "u4", 7: "f4", 8: "f8"}[f.datatype])
    dtype = np.dtype(dict(names=names, formats=formats, offsets=offsets, itemsize=step))
    v = np.ndarray((h, w), dtype=dtype, buffer=memoryview(msg.data), strides=(row, step)).reshape(-1)
    order = np.argsort(v["id"])
    require(np.array_equal(v["id"][order], np.arange(c.n)), "invalid_marker_ids")

    def array(columns):
        return np.column_stack([v[k] for k in columns])[order].astype(float)

    P, D = array(XYZ), array(DISP)
    if have_forces:
        F = array(LOAD)
    else:
        D -= instrument.zero[side]
        F = (instrument.stiffness[side] @ (D * 1000.0)[..., None])[..., 0]
    require(all(np.isfinite(q).all() for q in (P, D, F)), "invalid_tactile_sample")
    return P, D, F


def interpolate(poses, when, bracket):
    """Use a coincident sample or two enclosing FK samples. Never extrapolate."""
    if not poses or poses[-1][0] < when:
        return None
    require(poses[0][0] <= when, "unbracketed_past_pose")
    while len(poses) > 1 and poses[1][0] <= when:
        poses.popleft()
    ta, (pa, Ra) = poses[0]
    if ta == when:
        return pa, Ra, 0
    tb, (pb, Rb) = poses[1]
    require(0 < tb - ta <= bracket and ta < when < tb, "pose_bracket_too_wide")
    a = (when - ta) / (tb - ta)
    w = Rotation.from_matrix(Ra.T @ Rb).as_rotvec()
    return pa + a * (pb - pa), Ra @ Rotation.from_rotvec(a * w).as_matrix(), tb - ta


class Pairing:
    """One observation per pair in source time. An overrun never reuses a pad."""

    def __init__(self, instrument):
        self.cfg = instrument
        self.poses = deque(maxlen=256)
        self.pads = {}
        self.last = [None] * 3
        self.output = None
        self.bracket = self.skew = 0

    def add(self, channel, msg, now_ns, tactile_floor=None):
        cfg = self.cfg
        require(channel in (0, 1, 2), "unknown_channel")
        stamp = acquisition(msg, cfg.frames[channel])
        require(0 <= now_ns - stamp < cfg.c.age * NS, "stale_or_future_source")
        if channel and tactile_floor is not None:
            require(stamp >= tactile_floor, "pre_tare_sample")
        previous = self.last[channel]
        require(previous is None or stamp > previous, "duplicate_or_reordered_source")
        if channel and previous is not None:
            require(
                0.70 * cfg.period <= stamp - previous <= 1.30 * cfg.period, "missing_or_irregular_pad_frame"
            )
        self.last[channel] = stamp
        if channel == 0:
            self.poses.append((stamp, pose_array(msg.pose)))
        else:
            require(channel not in self.pads, "incomplete_previous_pair")
            self.pads[channel] = (stamp, unpack(msg, cfg, channel - 1))
        if len(self.pads) < 2:
            return None
        (a, L), (b, R) = self.pads[1], self.pads[2]
        self.skew = abs(a - b)
        require(self.skew <= cfg.c.skew * NS, "pad_time_skew")
        require(now_ns - min(a, b) < cfg.c.age * NS, "expired_while_pairing")
        when = (a + b) // 2
        pose = interpolate(self.poses, when, cfg.max_bracket)
        if pose is None:
            return None
        require(now_ns - self.poses[0][0] < cfg.c.age * NS, "expired_pose_while_pairing")
        p, B, self.bracket = pose
        self.pads.clear()
        require(self.output is None or when > self.output, "nonmonotone_fusion")
        self.output = when
        return TactileClouds(when / NS, p, B, *(np.stack([l, r]) for l, r in zip(L, R)))


class Endpoint:
    """Source time for the graph. A separate steady clock guards motion handoffs."""

    def __init__(self, cfg, estimator):
        self.cfg = cfg
        self.est = estimator
        self.sync = Pairing(cfg)
        self.offset = None
        self.floor = None
        self.support = None
        self.last_steady = None
        # Keep the full support window, clearance acquisition and monitored hold.
        self.stamps = deque(maxlen=1504 + int((ACQUIRE_S + POST_CLEAR_S) * NS / (0.7 * cfg.period)))

    def clear(self):
        self.sync = Pairing(self.cfg)
        self.offset = self.floor = self.support = self.last_steady = None
        self.stamps.clear()

    def reset(self, reason):
        self.clear()
        return self.est.abort(str(reason))

    def clock(self, utc, steady):
        if self.offset is None:
            self.offset = utc - steady
        require(self.last_steady is None or steady >= self.last_steady, "nonmonotone_receiver_clock")
        self.last_steady = steady
        require(abs((utc - steady) - self.offset) <= self.cfg.clock_limit, "source_clock_jump")
        return steady / NS

    def watchdog(self, utc, steady):
        if self.est.decoder is None:
            return None
        try:
            fail = self.est.deadline(self.clock(utc, steady))
            if fail:
                return self.reset(fail)
        except Exception as exc:
            return self.reset(exc)
        return None

    def decorate(self, r):
        if r is None:
            return None
        if r["status"] == "invalid":
            self.clear()
            return r
        if "frame" in r:
            r["frame"] = self.cfg.frames[0]
        if r.get("support_stamps_s") or r.get("bracket"):
            # Never round-trip Unix nanoseconds through a double. Local seconds
            # are for intervals, the original integers for association.
            raw = dict(self.stamps)
            if r.get("support_stamps_s"):
                r["support_stamps_ns"] = [raw[s] for s in r["support_stamps_s"]]
            if r.get("bracket"):
                r["bracket_ns"] = [raw[s] for s in r["bracket"]]
        return dict(
            r,
            timestamp_domain="system_utc_ns",
            seconds_to_utc_offset_ns=self.offset,
            last_frame_ns=self.sync.output,
            support_end_ns=self.support,
            pad_skew_ns=self.sync.skew,
            pose_bracket_ns=self.sync.bracket,
            load_source=self.cfg.law,
        )

    def command(self, msg, utc, steady):
        try:
            op = msg["op"]
            if op == "cancel":
                return self.reset("cancelled")
            if op in ("tare", "regrasp"):
                self.clear()
                self.floor = utc
            else:
                require(
                    self.sync.output is not None
                    and type(msg.get("after_stamp_ns")) is int
                    and msg["after_stamp_ns"] == self.sync.output,
                    "wrong_command_boundary",
                )
                require(not self.sync.pads, "split_pad_pair_at_command")
                if op == "seek":
                    self.support = None
                if op == "finish":
                    self.support = self.sync.output
            now = self.clock(utc, steady)
            return self.decorate(self.est.command(msg, now=now))
        except Exception as exc:
            return self.reset(exc)

    def sample(self, channel, msg, utc, steady):
        if self.est.decoder is None:
            return None
        try:
            self.clock(utc, steady)
            z = self.sync.add(channel, msg, utc, tactile_floor=self.floor)
            if z is None:
                return None
            z = replace(z, stamp=(self.sync.output - self.offset) / NS)
            self.stamps.append((z.stamp, self.sync.output))
            return self.decorate(self.est.observe(z))
        except Exception as exc:
            return self.reset(exc)


def listen(path, method="whitened"):
    """Listen on dedicated stamped topics. No subscriptions to old unclocked data."""
    cfg = Instrument.load(path, live=True)
    import rclpy
    from geometry_msgs.msg import PoseStamped
    from rclpy.clock import Clock, ClockType
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import PointCloud2
    from std_msgs.msg import String, UInt64

    from ros2.pose_planning_node_realtime_contact_line_v2 import live_estimator

    class StampedNode(Node):
        def __init__(self):
            super().__init__("blind_stamped_contact")
            self.ep = Endpoint(cfg, live_estimator(cfg.c, method=method, require_level=True))
            self.out = self.create_publisher(String, "/blind/contact", 10)
            self.ack = self.create_publisher(UInt64, "/blind/observed", 10)
            self.inputs = [self.create_subscription(String, "/blind/segment", self.command, 10)]
            for i, key in enumerate(("kinematics", "pad_l", "pad_r")):
                self.inputs.append(
                    self.create_subscription(
                        PoseStamped if i == 0 else PointCloud2,
                        "/blind/" + key,
                        lambda msg, k=i: self.sample(k, msg),
                        qos_profile_sensor_data,
                    )
                )
            self.clock_watch = Clock(clock_type=ClockType.STEADY_TIME)
            self.timer = self.create_timer(0.005, self.watch, clock=self.clock_watch)

        def watch(self):
            self.publish(self.ep.watchdog(time.time_ns(), time.monotonic_ns()))

        def publish(self, r):
            if r is not None:
                self.out.publish(String(data=encode(r)))

        def command(self, msg):
            try:
                cmd = json.loads(msg.data)
                self.publish(self.ep.command(cmd, time.time_ns(), time.monotonic_ns()))
            except Exception as exc:
                self.publish(self.ep.reset(exc))

        def sample(self, k, msg):
            before = self.ep.sync.output
            r = self.ep.sample(k, msg, time.time_ns(), time.monotonic_ns())
            self.publish(r)
            last = self.ep.sync.output
            if last is not None and last != before:
                self.ack.publish(UInt64(data=last))

    rclpy.init(args=[])
    node = StampedNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.ep.est.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
