"""Map existing decisions and tactile events to the verified movies, without rendering."""

import numpy as np

from report.charts import DIR, NAME
from tools.v6_evidence import rows
from tools.v6_results import load, require, save_csv

LABEL = {"global": "全局探索", "local": "局部探索", "assembly": "试装"}


def timecode(frame, fps):
    """Round down to milliseconds so that a seek cannot skip the indicated frame."""
    m, rem = divmod(int(frame) * 1000 // fps, 60_000)
    return f"{m:02d}:{rem // 1000:02d}.{rem % 1000:03d}"


def index_one(movie, actions, probes, attempts):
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
    require(len(first) == movie["media"]["decoded"], "display coverage")
    require(len(actions) == len(starts) == movie["actions"], "action count")
    require(np.array_equal(first[starts], bounds), "missing action start")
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
        frame_range = (left >= start) & (left < stop)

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
        release = segment("RELEASE")
        mapped = segment("MAP_WAIT", last=True) if probe and probe["added"] else None
        require((pivot is not None) == bool(probe and probe["n4_frames"]), "pivot visibility")
        require((release is not None) == bool(trial and trial["accepted"]), "release visibility")
        require(bool(mapped) == bool(probe and probe["added"]), "commit visibility")
        yield dict(
            seed=seed,
            step=act["step"],
            chapter=int(chapter[i]),
            tool=NAME[act["held"]],
            station=act["cell"] + 1,
            action=f"{int(pitch[i])} mm 补探" if pitch[i] else LABEL[act["scope"]],
            start_tc=timecode(start, fps),
            pivot_tc=pivot,
            mapped_tc=mapped,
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
    for movie in films:
        batch = [r for r in actions if r["seed"] == movie["seed"]]
        points.extend(index_one(movie, batch, probes, attempts))
    require(len(points) == sum(m["actions"] for m in films), "incomplete video index")
    save_csv(DIR / "videos" / "actions.csv", points)
    return points


if __name__ == "__main__":
    print(len(make(load(DIR / "videos.json")["films"])), "indexed actions")
