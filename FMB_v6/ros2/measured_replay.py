"""Recreate N2/N4 support estimates from a complete raw observation tape.

Only use the encoder data, marker displacements, the public phase boundaries
and commanded search directions. Re-estimate height. No recorded surface
points, force estimates, target poses or independent physics audit are inputs.
This module replays the sensor and planner boundaries of the simulated rig.
Use ros2.stream for the laboratory seven-topic protocol.
"""

import json
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np

from blind.geometry import BOARD, catalogue
from blind.packet import Frame
from blind.tactile import Decoder, InvalidTactile
from profiles import gravity_fit as gf
from profiles.qualification import qualify
from ros2.entry import EntryWatch, MeasuredSegment
from ros2.gravity import LOCAL_SAMPLES, ORIENTATION_SAMPLES, Reference
from ros2.grip_height import height_evidence
from ros2.withdrawal import Withdrawal
from tools.journal import save_json
from tools.marker_tape import Tape
from tools.optical_tape import BLOCK, blocks


@contextmanager
def frame_reader(folder, full=False):
    """Read compressed markers forward in small bounded blocks, preserving dtype."""
    folder = Path(folder)
    with np.load(folder / "telemetry.npz", allow_pickle=False) as t:
        stamp, q, jaw = (t[k] for k in ("stamp", "q", "aperture"))
        phase = t["phases"][t["phase"]]
        if not (
            q.shape == (len(stamp), 7)
            and jaw.shape == (len(stamp), 2)
            and len(stamp) == len(phase) > 10
            and np.isfinite(stamp).all()
            and np.isfinite(q).all()
            and np.isfinite(jaw).all()
            and (np.diff(stamp) > 0.0).all()
            and (np.diff(stamp) <= 0.055).all()
        ):
            raise ValueError("need complete ordered recording of encoders and both pads")
    with ExitStack() as stack:
        raw = precise = digital = None
        if (folder / "markers.npz").is_file():
            raw = stack.enter_context(Tape(folder / "markers.npz"))
        if full or raw is None:
            if (folder / "markers_digital.npz").is_file():
                digital = blocks(folder / "markers_digital.npz", len(stamp))
                stack.callback(digital.close)
            else:
                precise = stack.enter_context(Tape(folder / "markers_f64.npz", "f8"))
        if any(
            tape is not None and not np.array_equal(tape.index, np.arange(len(stamp)))
            for tape in (raw, precise)
        ):
            raise ValueError("need consecutive marker frames covering the entire run")

        def chunks():
            for i in range(0, len(stamp), BLOCK):
                n = min(len(stamp) - i, BLOCK)
                x = raw.read(n) if raw is not None else None
                if full or x is None:
                    y = precise.read(n) if precise is not None else next(digital)
                    if x is not None and not np.array_equal(y.astype("f4"), x, equal_nan=True):
                        raise ValueError("inconsistent tactile tapes")
                    x = y if full else y.astype("f4")
                yield i, x
            if digital is not None and next(digital, None) is not None:
                raise ValueError("trailing tactile blocks")

        source = chunks()
        first, data = next(source)
        pos = 0

        def read(i):
            nonlocal pos, first, data
            if i < pos or i >= len(stamp):
                raise ValueError("unordered segment or missing sensor packet")
            while i >= first + len(data):
                first, data = next(source)
            pos = i + 1
            return Frame(stamp[i], q[i], jaw[i], data[i - first].astype(float))

        yield stamp, phase, read
        # Always finish CRC and byte equality checks, including unread assembly frames.
        for _ in source:
            pass


def commands(folder, stamps, phase, kind):
    """Use only the planner's time windows, segment types and sweep headings.

    Do not copy any validity flags, fitted points, wrench data or map entries.
    Any unclosed probe at a protective stop cannot produce a point.
    """
    last = -1
    with (Path(folder) / "events.jsonl").open(encoding="utf-8") as f:
        for line in f:
            x = json.loads(line)
            if x["event"] != "probe":
                continue
            i, j = np.searchsorted(stamps, [x["start_stamp"], x["end_stamp"]], side="right")
            if (
                not 0 < i < j <= len(stamps)
                or i < last
                or stamps[i - 1] != x["start_stamp"]
                or stamps[j - 1] != x["end_stamp"]
                or (kind[i:j] != kind[i]).any()
            ):
                raise ValueError("discontinuous or overlapping planner window")
            last = j
            src = x["action"]["source"]
            a, b = {"datum": ("N1", "N2"), "height_check": ("N1", "height")}.get(src, ("N3", "N4"))
            steps = phase[i:j]
            if b != "height" and not np.any(steps == b):
                continue
            # A renewed free-space plateau ends the former seek. Only the
            # last continuous N3 prefix can support the ensuing N4. A new
            # hold and descent must physically separate successive prefixes.
            if b == "N4" and np.any(steps == "REFRESH"):
                new = np.flatnonzero((steps == "N3") & (np.roll(steps, 1) != "N3"))
                if len(new) < 2 or np.any(steps[: new[-1]] == "N4"):
                    raise ValueError("invalid reference renewal")
                for part in new[1:]:
                    if steps[part - 1] != "N1":
                        raise ValueError("renewal without descent")
                i += int(new[-1])
                steps = phase[i:j]
            inds = np.flatnonzero(np.isin(steps, [a, b, "UNLOAD"])) + i
            if (
                not len(inds)
                or not np.all(np.diff(inds) == 1)
                or phase[inds[0]] != a
                or phase[inds[-1]] != "UNLOAD"
                or not np.all(phase[inds[-3:]] == "UNLOAD")
            ):
                raise ValueError("discontinuous pivot or incomplete withdrawal")
            heading = x["action"]["direction"] if b == "N4" else None
            yield str(x["num"]), b, heading, inds


def plane_from_datums(values):
    if len(values) < 2 or not np.isfinite(values).all() or np.ptp(values) > 0.18:
        raise InvalidTactile("no repeatable unloaded N2 surface height")
    return float(np.median(values))


def plateaus(phase, name, start, stop):
    """Read only actual contiguous plateaus, without concatenating separate holds."""
    indices = np.flatnonzero(phase[start:stop] == name) + start
    return np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1) if len(indices) else []


def free_basis(dec, phase, read, start, stop):
    end = np.flatnonzero(phase[start:stop] == "N1") + start
    if not len(end):
        raise InvalidTactile("no_survey_after_gravity_hold")
    groups = plateaus(phase, "GRAVITY_HOLD", start, end[0])
    if len(groups) != 4 or any(len(ix) != ORIENTATION_SAMPLES for ix in groups):
        raise InvalidTactile("need_four_complete_orientations")
    holds = [[dec.read(read(i)) for i in ix] for ix in groups]
    if any(y.low(dec.tool) < BOARD[2] + 18.0 for ys in holds for y in ys):
        raise InvalidTactile("insufficient_free_clearance")
    return gf.identify(holds, dec.gravity)


def local_zero(dec, phase, read, stop, plane, gains, heading):
    # One physical N1, optionally followed by contiguous compliant entry.
    # No local reference is shared with a preceding probe.
    end_n1 = stop
    while end_n1 > 0 and phase[end_n1 - 1] == "ENTRY_SEARCH":
        end_n1 -= 1
    i = end_n1
    while i > 0 and phase[i - 1] == "N1":
        i -= 1
    start = i - LOCAL_SAMPLES
    if (
        i == end_n1
        or start < 1
        or phase[start - 1] == "FREE_HOLD"
        or not np.all(phase[start:i] == "FREE_HOLD")
    ):
        raise InvalidTactile("missing_current_free_hold")
    samples = [read(k) for k in range(start, i)]
    ys = [dec.read(f) for f in samples]
    if any(y.low(dec.tool) < plane + 0.35 for y in ys):
        raise InvalidTactile("insufficient_free_clearance")
    normal = [gf.marker_normal(y, f) for y, f in zip(ys, samples)]
    ref = gf.baseline(ys, normal, gains, dec.gravity, dec.tool.com)
    check = EntryWatch(dec.tool, plane, heading, ref.stamp)
    for k in range(i, stop):
        if k == end_n1:
            check.search()
        check.sample(dec.read(read(k)))
    return Reference(gains, ref, dec.gravity, dec.tool.com), check.proof(heading)


def estimate(sid, seg, indices, phase, read, dec, solve, method):
    """Support collection, withdrawal-only validation, then a single graph solve."""
    start = time.perf_counter()
    gate = None
    try:
        for i in indices:
            frame = read(i)
            y = dec.read(frame)
            if phase[i] == "UNLOAD":
                if gate is None:
                    gate = Withdrawal(seg)
                problem = gate.update(y)
                if problem:
                    raise InvalidTactile(problem)
                gate.announced = gate.clear
                continue
            if gate is not None:
                raise InvalidTactile("pivot_after_withdrawal")
            if method == "gravity" and seg.phase == "N4":
                seg.gravity_reference.add(y, gf.marker_normal(y, frame))
            if phase[i] == seg.phase and seg.ep is None and not seg.pivot():
                raise InvalidTactile(seg.reason)
            if not seg.sample(y):
                raise InvalidTactile(seg.reason)
        if gate is None or not gate.clear:
            raise InvalidTactile("insufficient_clearance")
        report = solve(sid, seg, True, method)
        report["solved_after_clear"] = True
    except InvalidTactile as exc:
        report = dict(
            session=sid,
            stage=seg.phase,
            status="invalid",
            valid=False,
            write_rim_point=False,
            reason=str(exc),
            solved_after_clear=False,
            estimate={"quality": "unconfirmed"},
        )
    if gate is not None:
        report["withdrawal"] = gate.evidence()
    report["wall_ms"] = (time.perf_counter() - start) * 1000
    return report


def height_tap(dec, phase, read, inds, plane):
    """One independent perimeter touch on the same fixed horizontal fixture."""
    down = inds[phase[inds] == "N1"]
    up = inds[phase[inds] == "UNLOAD"]
    if len(down) < 4 or len(up) < 3 or len(down) + len(up) != len(inds) or down[-1] + 1 != up[0]:
        raise InvalidTactile("missing_height_window")
    samples = [dec.read(read(i)) for i in down[-3:]]
    return height_evidence(samples, [dec.read(read(i)) for i in up], dec.tool, plane)


def replay_after_clear(folder, out, solve, method="gravity", full=True):
    """Re-estimate supports across tool changes without using simulator state."""
    folder = Path(folder)
    with np.load(folder / "telemetry.npz", allow_pickle=False) as t:
        kind = t["kind"]
    cat = catalogue()
    heights, points, episodes, grips = [], [], [], []
    plane = None
    with frame_reader(folder, full) as (stamp, phase, read):
        if kind.shape != stamp.shape or not np.allclose(np.diff(stamp), 0.020, rtol=0, atol=1.0e-7):
            raise InvalidTactile("need regular 50 Hz measurements")
        cmds = list(commands(folder, stamp, phase, kind))
        tares = plateaus(phase, "TARE", 0, len(phase))
        if not tares or (cmds and tares[0][0] >= cmds[0][-1][0]):
            raise InvalidTactile("tare required before any support")
        for index, tare in enumerate(tares):
            k = int(kind[tare[0]])
            end = tares[index + 1][0] if index + 1 < len(tares) else len(stamp)
            windows = [c for c in cmds if tare[0] < c[-1][0] < end]
            if not 0 <= k < len(cat) or np.any(kind[tare] != k):
                raise InvalidTactile("ambiguous inventory id")
            tool = cat[k]
            grip = dict(
                index=index + 1,
                kind=k,
                tool=tool.stem,
                stamp=float(stamp[tare[0]]),
                checks=[],
                qualified=False,
                windows=len(windows),
            )
            grips.append(grip)
            if not windows:
                grip["reason"] = "no_completed_support"
                continue
            if len(tare) != 12 or np.any(kind[tare[0] : windows[-1][-1][-1] + 1] != k):
                raise InvalidTactile("missing continuous tare or changed grasp")
            dec = Decoder(tool)
            dec.zero([read(i) for i in tare[:10]])
            if method == "gravity":
                gains = free_basis(dec, phase, read, tare[-1] + 1, end)
                grip["gravity_identification"] = gains
            for sid, stage, heading, inds in windows:
                if stage == "height":
                    if plane is None or index == 0:
                        raise InvalidTactile("height check without fixture reference")
                    check = height_tap(dec, phase, read, inds, plane)
                    grip["checks"].append(dict(session=sid, **check))
                    grip["qualified"] = check["valid"]
                    continue
                if stage == "N2" and (index != 0 or plane is not None):
                    raise InvalidTactile("unexpected renewal of fixture datum")
                if stage == "N4" and (plane is None or not grip["qualified"]):
                    raise InvalidTactile("unqualified fixture or unverified regrasp before N4")
                seg = MeasuredSegment(tool, stage, BOARD[2] if stage == "N2" else plane, heading)
                if method == "gravity" and stage == "N4":
                    seg.gravity_reference, seg.entry_proof = local_zero(
                        dec, phase, read, inds[0], plane, gains, heading
                    )
                z = estimate(sid, seg, inds, phase, read, dec, solve, method)
                z.update(
                    grasp=index + 1, kind=k, tool=tool.stem, entry_proof=getattr(seg, "entry_proof", None)
                )
                if (
                    stage == "N2"
                    and z["valid"]
                    and z["estimate"]["rank"] == 3
                    and z["estimate"]["model"] == "point"
                ):
                    heights.append(z["plane_mm"])
                    points.append(z["point_mm"])
                    if qualify(points, heights)["valid"]:
                        plane = plane_from_datums(heights)
                        grip["qualified"] = True
                episodes.append(z)
    summary = dict(
        method=method,
        defer_fit=True,
        raw_type="float64" if full else "float32",
        survey=qualify(points, heights),
        measured_height_mm=plane,
        datums_mm=heights,
        grasps=grips,
        frames=len(stamp),
        processed=len(episodes),
        valid=sum(z["valid"] for z in episodes),
        n2=sum(z["stage"] == "N2" for z in episodes),
        n4=sum(z["stage"] == "N4" for z in episodes),
        committed=sum(z["write_rim_point"] for z in episodes),
        corrected=sum(z["estimate"]["quality"] == "two_axis_gravity" for z in episodes),
        episodes=episodes,
    )
    # The complete marker archive has passed the stream checksum at this point.
    save_json(out, summary)
    print(
        "grasps",
        len(grips),
        "N2",
        summary["n2"],
        "N4",
        summary["n4"],
        "measured mm",
        plane,
        "rim candidates",
        summary["committed"],
    )
    return summary
