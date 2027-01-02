"""Map existing decisions and tactile events to the verified movies, without rendering."""

import numpy as np

from report.charts import DIR, NAME
from tools.v6_evidence import rows
from tools.v6_results import digest, load, require, save_csv

LABEL = {"global": "全局探索", "local": "局部探索", "assembly": "试装"}


def timecode(frame, fps):
    """Round down to milliseconds so that a seek cannot skip the indicated frame."""
    m, rem = divmod(int(frame) * 1000 // fps, 60_000)
    return f"{m:02d}:{rem // 1000:02d}.{rem % 1000:03d}"


def map_updates(movie):
    """Include changed non-target rows to make whole-board reassignment visible."""
    digest_info = movie["map_checks"]
    path = DIR / digest_info["file"]
    require(digest(path) == digest_info["sha256"], "map file changed")
    data = rows(path)
    fps = movie["media"]["fps"]
    with np.load(DIR / movie["coverage_map"], allow_pickle=False) as index:
        sources = index["first"]
        stamps = index["stamp_s"]
    points = {}
    locked = set()
    for r in data:
        frame = r["display_frame"]
        station = r["station"]
        require(sources[frame] == r["source_frame"] and stamps[frame] == r["sim_s"], "map timestamp")
        require(station not in locked, "rewritten lock")
        if r["locked"]:
            require(r["update"] == "released" and r["target"] and r["gate_pass"], "unmatched release")
            locked.add(station)
        old = points.get(station, [])
        require(len(r["xy_mm"]) == r["points"] and r["xy_mm"][: len(old)] == old, "moved observation")
        points[station] = r["xy_mm"]
        mat = r["match_100"]
        score = r["score_frame"]
        require((mat is None) == (r["kind"] is None) == (score is None), "missing match")
        if mat is not None:
            require(abs(mat - max(r["fit_100"], 0.98 * r["assignment_100"])) < 1e-8, "wrong confidence")
            require(score == frame + r["new_fit"] * digest_info["delay_frames"], "score chronology")
        yield dict(
            seed=movie["seed"],
            update_tc=timecode(frame, fps),
            score_tc=timecode(score, fps) if mat is not None else None,
            candidate=NAME[r["kind"]] if mat is not None else None,
            **r,
        )
    require(len(locked) == 9 and sum(map(len, points.values())) == movie["retained"], "map totals")
    require(sum(x["new_fit"] for x in data) == digest_info["scored_updates"], "score count")


def index_one(movie, actions, probes, attempts, maps):
    seed = movie["seed"]
    fps = movie["media"]["fps"]
    with np.load(DIR / movie["coverage_map"], allow_pickle=False) as data:
        first = data["first"]
        stamp = data["stamp_s"]
        bounds = data["action_source"]
        starts = np.searchsorted(first, bounds)
        chapter = np.searchsorted(data["chapter_output"], starts, side="right")
        phases = data["phase"]
        left, right = data["segment_output_first"], data["segment_output_last"]
        pitch = data["finer_pitch_mm"]
        held = data["kind"]
        collapse = data["collapse_source"]
        holds = data["wall_hold_source"]
        certificates = data["confirmation_source"]
    require(
        all(np.isin(samples, first).all() for samples in (collapse, holds, certificates)),
        "missing entry or hold evidence",
    )
    require(len(first) == movie["media"]["decoded"], "display coverage")
    require(len(actions) == len(starts) == movie["actions"], "action count")
    require(np.array_equal(first[starts], bounds), "missing action start")
    target = {r["event"]: r for r in maps if r["target"] and r["update"] != "released"}
    require(len(target) == len(actions), "missing map view")
    for i, act in enumerate(actions):
        require(act["step"] == i + 1 and act["locked"] + 1 == chapter[i], "wrong tool chapter")
        key = seed, act["step"]
        start = int(starts[i])
        stop = int(starts[i + 1]) if i + 1 < len(starts) else len(first)
        probe = probes.get(key)
        trial = attempts.get(key)
        require((probe is None) != (trial is None), "unclassified action")
        require((trial is not None) == (act["scope"] == "assembly"), "trial class")
        require(int(pitch[i]) == (act["pitch_mm"] if act["finer_site"] else 0), "grid pitch")
        if probe:
            require(probe["event"] == act["event"], "unmatched tactile observation")
        frame_range = (left >= start) & (left < stop) & (held == act["held"])

        def segment(label, last=False):
            ids = np.flatnonzero(frame_range & (phases == label))
            if not len(ids):
                return None
            return timecode(right[ids[-1]] if last else left[ids[0]], fps)

        entry = None
        if trial and trial["entry_detected"]:
            j = int(np.searchsorted(stamp, trial["entry"]))
            require(start <= j < stop and abs(stamp[j] - trial["entry"]) < 1e-6, "entry timing")
            entry = timecode(j, fps)
        pivot = segment("N4")
        # During RELEASE the hand may transition to the empty state.
        same_action = (left >= start) & (left < stop)
        released = np.flatnonzero(same_action & (phases == "RELEASE"))
        release = timecode(left[released[0]], fps) if len(released) else None
        mapped = segment("MAP_WAIT", last=True) if probe and probe["added"] else None
        view = target[act["event"]]
        require(view["station"] == act["cell"] + 1 and view["step"] == act["step"], "wrong map region")
        require(
            view["update_tc"] == (segment("MAP_WAIT", last=True) if probe else timecode(start, fps)),
            "unanchored map",
        )
        require(view["score_frame"] is None or start <= view["score_frame"] < stop, "score outside action")
        require((pivot is not None) == bool(probe and probe["n4_frames"]), "pivot visibility")
        require((release is not None) == bool(trial and trial["accepted"]), "release visibility")
        require(bool(mapped) == bool(probe and probe["added"]), "commit visibility")

        def window(samples):
            end = first[stop] if stop < len(first) else first[-1] + 1
            sel = samples[(samples >= first[start]) & (samples < end)]
            if not len(sel):
                return None, 0
            return timecode(np.searchsorted(first, sel[0]), fps), len(sel)

        cert_tc, cert_n = window(certificates)
        hold_tc, hold_n = window(holds)
        drop_tc, drop_n = window(collapse)
        require(cert_n == 4 * bool(probe and probe["entry_qualified"]), "missing four-frame proof")
        require(not pivot or hold_n == 5, "missing pre-pivot hold")
        require(drop_n == 4 * bool(probe and probe["preload_collapse"]), "missing preload history")
        yield dict(
            seed=seed,
            step=act["step"],
            chapter=int(chapter[i]),
            tool=NAME[act["held"]],
            station=act["cell"] + 1,
            action=f"{int(pitch[i])} mm 补探" if pitch[i] else LABEL[act["scope"]],
            start_tc=timecode(start, fps),
            n1_tc=segment("N1") if probe else None,
            entry_search_tc=segment("ENTRY_SEARCH"),
            entry_search_end_tc=segment("ENTRY_SEARCH", last=True),
            certified=probe.get("entry_qualified") if probe else None,
            proof_start_tc=cert_tc,
            n3_tc=segment("N3"),
            wall_hold_tc=hold_tc,
            wall_hold_frames=hold_n,
            collapse_history_tc=drop_tc,
            unload_tc=segment("UNLOAD") if probe else None,
            exit_guard=probe["limit_reason"] if probe and probe["alert"] else None,
            heading_deg=probe.get("heading_deg") if probe else None,
            pivot_tc=pivot,
            mapped_tc=mapped,
            map_view_tc=view["update_tc"],
            score_tc=view["score_tc"],
            new_fit=view["new_fit"],
            candidate=view["candidate"],
            map_points=view["points"],
            fit_100=view["fit_100"],
            assignment_100=view["assignment_100"],
            match_100=view["match_100"],
            support=view["support"],
            q85_mm=view["q85_mm"],
            gate_pass=view["gate_pass"],
            evidence=view["evidence"],
            entry_tc=entry,
            reseat_tc=segment("RESEAT"),
            release_tc=release,
            alert=probe["alert"] if probe else None,
            outcome=act["outcome"],
            display_frame=start,
            source_frame=int(first[start]),
            sim_s=round(float(stamp[start]), 3),
            event=act["event"],
            trial_event=trial["event"] if trial else None,
        )


def make(films):
    actions = rows(DIR / "actions.csv")
    probes = {(r["seed"], r["step"]): r for r in rows(DIR / "probe_guards.csv")}
    attempts = {(r["seed"], r["step"]): r for r in rows(DIR / "attempts.csv")}
    points = []
    maps = []
    for movie in films:
        batch = [r for r in actions if r["seed"] == movie["seed"]]
        observed = list(map_updates(movie))
        maps.extend(observed)
        points.extend(index_one(movie, batch, probes, attempts, observed))
    require(len(points) == sum(m["actions"] for m in films), "incomplete video index")
    save_csv(DIR / "videos" / "actions.csv", points)
    save_csv(DIR / "videos" / "matches.csv", maps)
    return points


if __name__ == "__main__":
    print(len(make(load(DIR / "videos.json")["films"])), "indexed actions")
