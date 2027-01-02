"""改进版接触估计端。使用原 v2 的七路观测，永不发布运动指令。

python -m ros2.pose_planning_node_realtime_contact_line_v2 replay RUN --method gravity --raw64 --out estimates.json
python -m ros2.pose_planning_node_realtime_contact_line_v2 listen --calibration CAL.json

实物时由运动规划器在 /blind/segment 送出分段通知。估计器独立检查触觉、
时间、夹持、秩、滑移、闭环回差。启用 --verify-unload 时，N4 的 finish 只缓存候选，确认卸载后才允许 commit。
启用 --require-level 时，N4 只接受三个独立 N2 净空确认后求出的板高。
启用 --defer-fit 时，N2、N4 支撑阶段只收帧和逐帧质检，在卸载确认后的 commit 时才求解。
--method gravity 还需要同次握持的四个空中静止段、三点定高和每段独立空载参考。
在 listen 的 gravity 模式，收到 clear 后发 prepare_fit，持续发送测量，
收到 fit_ready 后再 commit。N4 必须先通过低载下的材料点跟随检查，再验证净空。
同板换件时可用 park、regrasp、四次 gravity_hold、height_seek、height_return 复核定高。
free_hold 须携带预定 direction_xy。遇阻转入认证时发 entry_search。seek 在 N3 开始前发，触面不能触发 N4。
长射线在未接触且退回净空后，以新 session 发 free_hold，切断旧测量段。回放按时间顺序重建每个工具的基准，定高后逐握持复核。
"""

import argparse
import json
import sys
import time
from pathlib import Path

if __package__ in ("", None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from blind.geometry import catalogue
from blind.tactile import InvalidTactile
from profiles.contact_refit import refit
from profiles.qualification import qualify
from ros2.entry import EntryWatch, MeasuredSegment
from ros2.gravity import CalibrationSequence, measured
from ros2.grip_height import HeightCheck
from ros2.tac3d import CHANNELS, Calibration, Synchronizer, Tac3DDecoder, cloud_xyz, pose_array
from ros2.withdrawal import Withdrawal
from tools.journal import clean, encode

METHODS = ("whitened", "original", "gravity")


def estimate_message(session, seg, finish, method="whitened"):
    """A second pass is only allowed after a complete, accepted pivot.

    Previews cannot commit points. Include support stamps with final messages
    so a recorder can distinguish clock jitter from a decoder discrepancy.
    The timestamp convention is seconds in the incoming session clock.
    """
    if method not in METHODS:
        raise ValueError("unknown contact method")
    r = seg.output(finish)
    stamps = []
    details = {}
    if finish and seg.ep is not None:
        stamps = [y.stamp for y in seg.ep.frames]
        if method in ("whitened", "gravity") and r.accepted:
            r = refit(seg.ep, r)
        if method == "gravity" and seg.phase == "N4" and r.accepted:
            ref = getattr(seg, "gravity_reference", None)
            if ref is None:
                raise InvalidTactile("matching_local_reference_required")
            if r.model == "point" and seg.ep.seed.get("poly") is not None:
                r, details["gravity_comparison"] = ref.propose(seg.ep, r)
    valid = bool(finish and r.accepted)
    point = bool(valid and seg.phase == "N4" and r.model == "point" and r.rank == 3)
    return clean(
        dict(
            session=session,
            stage=seg.phase,
            status="final" if finish else "preview",
            sample_time=seg.last,
            method=method,
            samples=seg.frames,
            support_stamps_s=stamps,
            bracket=seg.bracket,
            entry_proof=getattr(seg, "entry_proof", None),
            plane_mm=seg.plane,
            frame="lbr_base",
            units=["mm", "N", "N mm"],
            valid=valid,
            write_rim_point=point,
            point_mm=r.point if valid else None,
            axis=r.direction if valid and r.model == "line" else None,
            estimate=r,
            **details,
        )
    )


class Estimator:
    def __init__(
        self, calibration, method="whitened", verify_unload=False, defer_fit=False, require_level=False
    ):
        self.require_level = require_level or method == "gravity"
        self.datums = []
        self.survey = None
        defer_fit = defer_fit or self.require_level
        self.verify_unload = verify_unload or defer_fit
        self.defer_fit = defer_fit
        self.pending = None
        if method not in METHODS:
            raise ValueError("unknown contact method")
        self.method = method
        self.c = calibration
        self.tools = {t.stem: t for t in catalogue()}
        self.session = None
        self.decoder = None
        self.calibration_sequence = None
        self.entry_watch = self.entry_dir = None
        self.seg = None
        self.zero = []
        self.last_seen = None
        self.waiting_since = None
        self.epoch = 0
        self.used = set()
        self.parked = self.height = None
        self.recheck = False

    def status(self, kind, **extra):
        return dict(
            status=kind, session=self.session, epoch=self.epoch, write_rim_point=False, valid=False, **extra
        )

    def abort(self, reason):
        self.datums.clear()
        self.parked = self.height = None
        self.recheck = False
        self.survey = None
        self.pending = None
        if self.seg:
            self.seg.invalidate(reason)
        self.seg = None
        self.zero = []
        self.decoder = None
        self.calibration_sequence = None
        self.entry_watch = self.entry_dir = None
        self.last_seen = None
        self.waiting_since = None
        return self.status("invalid", reason=reason)

    def deadline(self, now):
        """Evaluate the live monotonic clock. Offline replay uses recorded timestamps."""
        if self.decoder is None:
            return None
        start = self.last_seen if self.last_seen is not None else self.waiting_since
        if start is None:
            return None
        if not np.isfinite(now) or now < start:
            return "invalid_clock"
        if now - start >= self.c.stale:
            return "stream_timeout" if self.last_seen is not None else "first_bundle_timeout"
        if self.pending is not None and self.pending.expired(now):
            return "withdrawal_timeout"
        return None

    def command(self, msg, *, now=None):
        try:
            return self._command(msg, now=now)
        except Exception:
            self.abort("command_failed")
            raise

    def _command(self, msg, *, now=None):
        if not isinstance(msg, dict) or not isinstance(msg.get("op"), str):
            raise InvalidTactile("command must specify an operation")
        op = msg["op"]
        sid = msg.get("session")
        if op == "cancel":
            return self.abort("cancelled")
        if self.pending is not None and op != "commit":
            return self.abort("withdrawal_pending")
        if op in ("tare", "regrasp"):
            # Only explicit continuity across a grasp change can retain a
            # fixture certificate. A fault, tare or restart destroys it.
            saved, self.parked = self.parked, None
            self.recheck = op == "regrasp"
            if self.recheck and (not saved or self.method != "gravity" or self.decoder is not None):
                return self.abort("parked_fixture_required")
            if self.seg is not None or self.height is not None:
                raise InvalidTactile("finish or cancel the previous support first")
            if msg["tool"] not in self.tools:
                raise ValueError("unknown tool stem")
            self.datums.clear()
            self.survey = None
            if self.recheck:
                self.survey, self.datums = saved
            self.decoder = Tac3DDecoder(self.tools[msg["tool"]], self.c)
            self.calibration_sequence = (
                CalibrationSequence(self.decoder) if self.method == "gravity" else None
            )
            self.zero = []
            self.entry_watch = self.entry_dir = None
            self.last_seen = None
            self.waiting_since = now
            self.session = None
            return self.status("collect_free", required=self.c.tare)
        if self.decoder is None or not self.decoder.ready:
            raise InvalidTactile("tare required")
        if now is not None:
            problem = self.deadline(now)
            if problem:
                return self.abort(problem)
            if self.last_seen is None or now - self.last_seen >= self.c.age:
                return self.abort("stale_before_command")
        calibration = self.calibration_sequence
        if calibration and calibration.collecting:
            return self.abort("unfinished_reference")
        if self.height is not None:
            if op != "height_return" or sid != self.session:
                return self.abort("unfinished_height_check")
            self.height.retreat()
            return self.status("height_withdrawing")
        if self.recheck and op not in ("gravity_hold", "height_seek"):
            return self.abort("same_grasp_height_required")
        if op == "height_seek":
            if not (
                self.recheck
                and calibration
                and calibration.gains
                and self.survey
                and self.survey["valid"]
                and isinstance(sid, str)
                and sid
                and sid not in self.used
            ):
                return self.abort("unexpected_height_check")
            self.used.add(sid)
            self.epoch += 1
            self.session = sid
            self.height = HeightCheck(self.decoder.tool, self.survey["datum_mm"])
            return self.status("height_seeking")
        if op == "end_search":
            # A normal empty search yields no point, no residual local tare,
            # and no authority to move. A fault still requires cancel/abort.
            if (
                not calibration
                or sid != self.session
                or not sid
                or not (self.entry_watch or self.seg)
                or (self.seg and (self.seg.ep or self.seg.phase != "N4" or self.seg.reason))
            ):
                return self.abort("invalid_empty_search")
            if self.seg:
                self.seg.invalidate("empty_search")
            self.seg = self.entry_watch = self.entry_dir = None
            self.used.add(sid)
            calibration.reference = calibration.session = None
            return self.status("search_closed")
        if op == "park":
            if (
                self.entry_watch
                or self.method != "gravity"
                or self.seg
                or not self.survey
                or not self.survey["valid"]
            ):
                return self.abort("unqualified_fixture")
            self.parked = (self.survey, self.datums.copy())
            self.survey = self.decoder = self.calibration_sequence = None
            self.last_seen = self.waiting_since = self.session = None
            return self.status("fixture_parked")
        if (
            op == "free_hold"
            and self.seg
            and self.seg.phase == "N4"
            and self.seg.ep is None
            and self.seg.bracket is None
            and sid not in self.used
        ):
            # New reference must prove its own 64-frame clearance. The old
            # seek loses all observations, including its candidate history.
            self.seg.invalidate("superseded_free_seek")
            self.seg = None
        if op == "entry_search":
            if not self.entry_watch or self.seg or sid != self.session:
                return self.abort("missing_N1_descent")
            self.entry_watch.search()
            return self.status("checking_entry", required=4)
        if op in ("gravity_hold", "free_hold"):
            if not calibration or self.entry_watch or self.seg or (op == "free_hold" and sid in self.used):
                return self.abort("unexpected_reference")
            event, data = calibration.begin(msg, self.survey)
            self.entry_watch = None
            self.entry_dir = msg.get("direction_xy")
            if op == "free_hold":
                # Reject a malformed heading before collecting a baseline.
                EntryWatch(self.decoder.tool, self.survey["datum_mm"], self.entry_dir, self.last_seen)
            self.session = sid if op == "free_hold" else None
            return self.status(event, **data)
        if op == "commit":
            pending = self.pending
            if not pending or sid != self.session:
                return self.abort("no_matching_withdrawal")
            if not pending.clear:
                return self.abort("insufficient_clearance")
            candidate = pending.candidate
            if pending.unsolved is not None:
                start = time.monotonic()
                candidate = estimate_message(sid, pending.unsolved, True, self.method)
                latency = time.monotonic() - start
                if now is not None and self.deadline(now + latency):
                    return self.abort("expired_during_fit")
                candidate.update(epoch=self.epoch, solved_after_clear=True)
            out = dict(candidate, withdrawal=pending.evidence())
            self.pending = None
            if self.require_level:
                if out["stage"] == "N2":
                    valid = (
                        out["valid"]
                        and out["estimate"]["rank"] == 3
                        and out["estimate"]["model"] == "point"
                    )
                    if not valid:
                        return self.abort("invalid_level_support")
                    self.datums.append((list(out["point_mm"]), float(out["plane_mm"])))
                    if len(self.datums) == 3:
                        points, heights = zip(*self.datums)
                        self.survey = qualify(points, heights)
                        if not self.survey["valid"]:
                            failed = self.survey
                            return dict(self.abort("fixture_survey_failed"), survey=failed)
                out.update(survey=self.survey, confirmed_datums=len(self.datums))
            return out
        if op == "seek":
            if self.seg or not isinstance(sid, str) or not sid or sid in self.used:
                raise InvalidTactile("new session string required after finish")
            self.used.add(sid)
            self.epoch += 1
            self.session = sid
            if self.require_level and msg["stage"] == "N4":
                if not self.survey or not self.survey["valid"]:
                    return self.abort("unqualified_fixture")
                # Only the confirmed height can enter N4. Reject a conflicting
                # externally supplied number, even if it looks plausible.
                plane = self.survey["datum_mm"]
                supplied = float(msg.get("plane_mm", plane))
                if not np.isfinite(supplied) or abs(plane - supplied) > 0.005:
                    return self.abort("conflicting_plane")
            else:
                if self.require_level and self.survey is not None:
                    return self.abort("tare_before_new_survey")
                plane = msg["plane_mm"]
            self.seg = MeasuredSegment(self.decoder.tool, msg["stage"], plane, msg.get("direction_xy"))
            if calibration:
                if self.seg.phase == "N4":
                    if not self.entry_watch:
                        return self.abort("missing_entry_window")
                    self.seg.entry_proof = self.entry_watch.proof(self.seg.d)
                    self.entry_watch = None
                calibration.attach(self.seg, sid, self.last_seen)
            return self.status("seeking", stage=self.seg.phase, plane_mm=float(plane))
        if not self.seg or sid != self.session:
            raise InvalidTactile("stale session or stage")
        if op == "pivot":
            if not self.seg.pivot():
                return self.abort(self.seg.reason)
            return self.status(
                "pivot", model=self.seg.ep.model, seed_mm=self.seg.ep.seed["p"], axis=self.seg.ep.seed["t"]
            )
        if op == "finish":
            if self.defer_fit:
                if not self.seg.ep or self.seg.reason or self.seg.ep.failure:
                    return self.abort(self.seg.reason or "no_usable_pivot")
                stage = self.seg.phase
                self.pending = Withdrawal(self.seg)
                self.seg = None
                return self.status("withdrawing", stage=stage, computed=False)
            result = estimate_message(sid, self.seg, True, self.method)
            result["epoch"] = self.epoch
            if self.verify_unload and result["write_rim_point"]:
                self.pending = Withdrawal(self.seg, result)
                self.seg = None
                return self.status("withdrawing", stage="N4")
            self.seg = None
            return result
        raise ValueError("unknown operation")

    def observe(self, batch):
        # Users may embed the estimator directly, without the ROS exception
        # handler. A corrupt sample must invalidate even a previously clear gate.
        try:
            return self._observe(batch)
        except Exception:
            self.abort("observation_failed")
            raise

    def _observe(self, batch):
        if self.decoder is None:
            return None
        if not np.isfinite(batch.stamp):
            return self.abort("invalid_time")
        if self.last_seen is None and self.waiting_since is not None:
            problem = self.deadline(batch.stamp)
            if problem:
                return self.abort(problem)
        if self.last_seen is not None and not 0.0 < batch.stamp - self.last_seen < self.c.stale:
            return self.abort("stale_bundle")
        self.last_seen = batch.stamp
        self.waiting_since = None
        if not self.decoder.ready:
            self.zero.append(batch)
            if len(self.zero) < self.c.tare:
                return None
            self.decoder.zero(self.zero)
            self.zero = []
            return self.status("tared")
        y = self.decoder.read(batch)
        if self.height:
            proof = self.height.sample(y)
            if proof is None:
                return None
            self.height = None
            self.recheck = not proof["valid"]
            return self.status("height_verified" if not self.recheck else "height_retry", evidence=proof)
        calibration = self.calibration_sequence
        if calibration and calibration.collecting:
            response = calibration.sample(*measured(self.decoder, batch, y))
            if response:
                event, data = response
                if event == "local_ready":
                    self.entry_watch = EntryWatch(
                        self.decoder.tool, self.survey["datum_mm"], self.entry_dir, y.stamp
                    )
                return clean(self.status(event, **data))
            return None
        if self.pending:
            fail = self.pending.update(y)
            if fail:
                return self.abort(fail)
            return self.after_withdrawal_sample(y)
        if not self.seg:
            if self.entry_watch and self.entry_watch.sample(y):
                return self.status("entry_ready", evidence=self.entry_watch.proof(self.entry_dir))
            return None
        if calibration and self.seg.phase == "N4":
            y, normal = measured(self.decoder, batch, y)
            self.seg.gravity_reference.add(y, normal)
        before = self.seg.bracket
        if self.seg.frames >= 1500:
            return self.abort("segment_timeout")
        if not self.seg.sample(y):
            return self.abort(self.seg.reason)
        if self.seg.bracket and before is None:
            return self.status("onset", bracket=self.seg.bracket, force_N=y.force)
        if not self.defer_fit and self.seg.ep and self.seg.frames % 10 == 0:
            result = estimate_message(self.session, self.seg, False, self.method)
            result["epoch"] = self.epoch
            return result
        return None

    def after_withdrawal_sample(self, y):
        """Called only after the complete new observation passes Withdrawal.update."""
        if self.pending.clear and not self.pending.announced:
            self.pending.announced = True
            return self.status("clear", withdrawal=self.pending.evidence())
        return None

    def close(self):
        self.abort("closed")


def live_estimator(calibration, method, verify_unload=False, defer_fit=False, require_level=False):
    if method == "gravity":
        from ros2.background import BackgroundEstimator

        return BackgroundEstimator(calibration)
    return Estimator(calibration, method, verify_unload, defer_fit, require_level)


def listen(calibration, method="whitened", verify_unload=False, defer_fit=False, require_level=False):
    if not calibration.confirmed:
        raise ValueError(
            "实物端须先完成并确认外参、量纲、方向、工具质心与自由夹持标定。可直接用 replay 离线复查。"
        )
    import rclpy
    from geometry_msgs.msg import Pose
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from std_msgs.msg import String
    from tutorial_interfaces.msg import Cloud

    class ContactNode(Node):
        def __init__(self):
            super().__init__("blind_contact_line_v2")
            self.est = live_estimator(calibration, method, verify_unload, defer_fit, require_level)
            self.sync = Synchronizer(calibration)
            self.output_pub = self.create_publisher(String, "/blind/contact", 10)
            self.inputs = [self.create_subscription(String, "/blind/segment", self.on_command, 10)]
            for k in CHANNELS:
                self.inputs.append(
                    self.create_subscription(
                        Pose if k == "pose" else Cloud,
                        "/lbr/state/pose" if k == "pose" else "/" + k,
                        lambda msg, n=k: self.on_sample(n, msg),
                        qos_profile_sensor_data,
                    )
                )
            self.timer = self.create_timer(0.01, self.watchdog)

        def publish(self, data):
            if data is not None:
                self.output_pub.publish(String(data=encode(data)))

        def fail(self, reason):
            self.sync = Synchronizer(calibration)
            self.publish(self.est.abort(str(reason)))

        def on_command(self, msg):
            try:
                cmd = json.loads(msg.data)
                if method == "gravity" and cmd.get("op") in ("prepare_fit", "commit") and self.sync.latest:
                    return self.fail("split_bundle_at_command")
                if cmd.get("op") in (
                    "seek",
                    "entry_search",
                    "end_search",
                    "tare",
                    "regrasp",
                    "park",
                    "height_seek",
                    "cancel",
                    "gravity_hold",
                    "free_hold",
                ):
                    self.sync.latest.clear()
                self.publish(self.est.command(cmd, now=time.monotonic()))
            except Exception as exc:
                self.fail(exc)

        def on_sample(self, name, msg):
            try:
                ts = time.monotonic()
                value = pose_array(msg) if name == "pose" else cloud_xyz(msg, calibration.n)
                fused = self.sync.add(name, value, ts)
                if fused:
                    self.publish(self.est.observe(fused))
            except Exception as exc:
                self.fail(exc)

        def watchdog(self):
            problem = self.est.deadline(time.monotonic())
            if problem:
                self.fail(problem)

    rclpy.init(args=[])
    node = ContactNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.est.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def replay(d, out, method="gravity", verify_unload=True, *, full=True):
    """Offline N2/N4 processing always waits for verified withdrawal."""
    from ros2.measured_replay import replay_after_clear

    return replay_after_clear(d, out, estimate_message, method, full)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    cmd = p.add_subparsers(dest="operation", required=True)
    q = cmd.add_parser("listen")
    q.add_argument(
        "--stamped",
        action="store_true",
        help="time-aligned pose and dual tactile PointCloud2, requires level survey",
    )
    q.add_argument("--calibration", type=Path, required=True)
    q.add_argument(
        "--require-level",
        action="store_true",
        help="Require three confirmed N2 supports before N4. Implies --defer-fit.",
    )
    q.add_argument(
        "--defer-fit",
        action="store_true",
        help="N2 and N4: no graph solve under load, require clear and commit",
    )
    q.add_argument(
        "--verify-unload",
        action="store_true",
        help="N4 requires measured withdrawal and commit after finish",
    )
    q.add_argument("--method", choices=METHODS, default="gravity")
    q = cmd.add_parser("replay")
    q.add_argument("--method", choices=METHODS, default="gravity")
    q.add_argument("run", type=Path)
    q.add_argument(
        "--defer-fit",
        action="store_true",
        help="Re-estimate N2 height and N4 edges only after clearance using full raw packets",
    )
    q.add_argument(
        "--raw64",
        action="store_true",
        help="Use full-precision marker archive (default)",
    )
    q.add_argument("--verify-unload", action="store_true")
    q.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.operation == "listen" and a.stamped:
        from ros2.stamped import listen as stamped_listen

        stamped_listen(a.calibration, a.method)
    elif a.operation == "listen":
        listen(Calibration.load(a.calibration), a.method, a.verify_unload, a.defer_fit, a.require_level)
    else:
        replay(a.run, a.out, a.method, full=True)


if __name__ == "__main__":
    main()
