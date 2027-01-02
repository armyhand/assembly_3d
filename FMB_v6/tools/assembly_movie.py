"""Build five full-length post-validation films without starting physics.

The measurement index saved per output frame represents the left endpoint
of its associated source interval. All intervals are nonempty, ordered and
contiguous, from sample 0 through the extra final audit observation.
"""

import argparse
import csv
import hashlib
import json
import subprocess
import tempfile
import time
from fractions import Fraction
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from tools.movie_graphics import SHORT, Graphics, H, W
from tools.movie_panel import MapPanel
from tools.movie_timeline import FPS, SEQUENCE, Record, check, split_runs
from tools.v6_results import save_csv


def digest(file):
    m = hashlib.sha256()
    with file.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            m.update(block)
    return m.hexdigest()


def chosen(results):
    with (results / "boards.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    check([int(r["seed"]) for r in rows] == list(range(10, 30)), "requires complete 10–29 table")
    ranked = sorted((float(x["elapsed_s"]), int(x["seed"])) for x in rows if x["complete"] == "True")
    check(len(ranked) >= 5, "requires at least five complete boards")
    # Update the same five films in place whenever the board passed.
    preferred = {11, 13, 14, 20, 28}
    selected = preferred.intersection(s for t, s in ranked)
    for t, s in reversed(ranked):
        if len(selected) == 5:
            break
        selected.add(s)
    return [s for t, s in ranked if s in selected]


def chapter_file(r, filename):
    lines = [
        ";FFMETADATA1",
        f"title=FMB_small | 触觉盲装配 | 种子 {r.seed}",
        "comment=Isaac Sim 离线三维回放，连续变速。三维视图仅作展示。",
    ]
    for j, (k, a, b) in enumerate(zip(SEQUENCE, r.chapters, [*r.chapters[1:], len(r.display)])):
        lines += [
            "[CHAPTER]",
            f"TIMEBASE=1/{FPS}",
            f"START={a}",
            f"END={b}",
            f"title={j + 1:02d}  {SHORT[k]}",
        ]
    filename.write_text("\n".join(lines) + "\n", encoding="utf-8")


def check_maps(cap, r):
    """Compare decoded overviews and insets at the first fit and all nine physical attempts."""
    first = next(x for x in r.board.rows if x["target"] and x["new_fit"])
    samples = [first["display_frame"], first["score_frame"]]
    samples.extend(x["score_frame"] for x in r.board.rows if x["target"] and x["update"] == "choice")
    panel = MapPanel(r.board)
    test = np.zeros((H, W, 3), "u1")
    errors = []
    for frame in samples:
        source = int(r.display[frame])
        check(cap.set(cv2.CAP_PROP_POS_FRAMES, frame), "panel seek failed")
        ok, decoded = cap.read()
        check(ok and abs(cap.get(cv2.CAP_PROP_POS_FRAMES) - frame - 1) < 0.1, "panel frame")
        panel.paint(test, r, source)
        # Compare *content*, allowing chroma subsampling and compression.
        for box in (np.s_[510:962, 1308:], np.s_[160:590, 24:330]):
            actual = decoded[box][:, :, ::-1]
            err = float(cv2.absdiff(test[box], actual).mean())
            check(err < 9.0, f"incorrect decoded map at frame {frame}, MAE={err:g}")
            errors.append(err)
    return dict(frames=samples, max_mean_absolute_channel_difference=max(errors))


def validate(path, record):
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    probe = subprocess.run(
        [
            exe,
            "-hide_banner",
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-threads",
            "3",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-progress",
            "pipe:1",
            "-nostats",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    check(not probe.stderr.strip(), "video packet error")
    decoded = int([row.split("=")[1] for row in probe.stdout.splitlines() if row.startswith("frame=")][-1])
    meta = subprocess.run(
        [exe, "-v", "error", "-i", str(path), "-f", "ffmetadata", "-"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    chapter_data = meta.split("[CHAPTER]")[1:]
    check(len(chapter_data) == len(record.chapters) == 9, "chapter count")
    boundaries = [*record.chapters, decoded]
    chapter_errors = []
    for j, (chapter, k) in enumerate(zip(chapter_data, SEQUENCE, strict=True)):
        values = dict(line.split("=", 1) for line in chapter.splitlines() if "=" in line)
        check(values["title"].strip() == f"{j + 1:02d}  {SHORT[k]}", "chapter order")
        unit = Fraction(values["TIMEBASE"])
        for key, frame in zip(("START", "END"), boundaries[j : j + 2], strict=True):
            error_s = abs(unit * int(values[key]) - Fraction(frame, FPS))
            chapter_errors.append(float(error_s) * 1000)
    # MP4 chapter timestamps are normally rounded to the nearest millisecond.
    check(max(chapter_errors) < 1000 / (2 * FPS), "chapter does not select its intended frame")
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 3])
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    check(decoded == len(record.display) and (w, h, fps) == (W, H, FPS), "decoded length or size")
    panels = check_maps(cap, record)
    cap.release()
    return dict(
        decoded=decoded,
        fps=FPS,
        size=[w, h],
        chapters=len(chapter_data),
        chapter_max_error_ms=max(chapter_errors),
        decode_errors=0,
        decoded_panels=panels,
        seconds=decoded / FPS,
    )


def evidence(path, record, results, filename=None):
    r = record
    idx = r.display
    end = r.exclusive
    changes = split_runs(r.phase, r.kind)
    first = np.searchsorted(idx, changes[:-1])
    last = np.searchsorted(idx, changes[1:]) - 1
    check(
        np.array_equal(idx[first], changes[:-1]) and np.array_equal(idx[last], changes[1:] - 1),
        "lost segment ends",
    )
    check(
        np.all(end[:-1] == idx[1:]) and idx[0] == 0 and end[-1] == r.n and np.all(end > idx),
        "noncontiguous source spans",
    )
    check(
        np.all((np.repeat(r.phase[idx], end - idx) == r.phase))
        and np.all(np.repeat(r.kind[idx], end - idx) == r.kind),
        "unrepresented stage or grasp",
    )
    controls = np.flatnonzero(
        np.isin(r.phase, ["ENTRY_TEST", "SEAT", "RESEAT", "VERIFY_UNLOAD", "RELAX", "RELEASE"])
    )
    check(np.all(np.isin(controls, idx)), "missing critical sample")
    check(np.all(np.isin(r.wall_samples + r.collapse_samples, idx)), "missing measured preload")
    check(np.all(np.isin(r.acts + [p[0] for p in r.seats] + [p[0] for p in r.added], idx)), "missing event")
    out = results / "videos"
    out.mkdir(parents=True, exist_ok=True)
    index = out / f"seed{r.seed}.npz"
    matches = out / f"seed{r.seed}_map.csv"
    save_csv(matches, r.board.rows)
    np.savez_compressed(
        index,
        first=idx.astype("i4"),
        after=end.astype("i4"),
        stamp_s=r.stamp[idx],
        segment_source_edges=changes.astype("i4"),
        segment_output_first=first.astype("i4"),
        segment_output_last=last.astype("i4"),
        phase=r.phase[changes[:-1]],
        kind=r.kind[changes[:-1]],
        action_source=np.array(r.acts, "i4"),
        finer_pitch_mm=r.finer_pitch[r.acts],
        chapter_output=np.array(r.chapters, "i4"),
        event_source=r.anchors.astype("i4"),
        confirmation_source=np.asarray(r.check_samples, "i4"),
        wall_hold_source=np.asarray(r.wall_samples, "i4"),
        collapse_source=np.asarray(r.collapse_samples, "i4"),
    )
    outdata = dict(
        seed=r.seed,
        filename=filename or path.name,
        bytes=path.stat().st_size,
        sha256=digest(path),
        media=validate(path, r),
        replay_source="50 Hz post-run audit plus aligned controller events",
        source_frames=r.n,
        controller_frames=r.n - 1,
        first_s=float(r.stamp[0]),
        last_s=float(r.stamp[-1]),
        stages=len(first),
        finer_probes=int(np.count_nonzero(r.finer_pitch[r.acts])),
        by_stage=r.by_stage,
        **r.totals,
        minimum_stage_frames=int(np.min(last - first + 1)),
        missing_stages=0,
        missing_source_intervals=0,
        critical_frames_kept=len(controls),
        event_frames_kept=len(r.anchors),
        marker_panel_frames=int(
            (
                (r.cell[idx] >= 0)
                & np.isin(r.phase[idx], ["N1", "ENTRY_SEARCH", "N3", "N4", "UNLOAD", "REFRESH"])
            ).sum()
        ),
        max_bin_frames=int(max(end - idx)),
        chapter_frames=r.chapters,
        coverage_map="videos/" + index.name,
        map_checks=dict(**r.board.summary, file="videos/" + matches.name, sha256=digest(matches)),
        inputs={
            k: digest(r.root / k)
            for k in [
                "markers_digital.npz",
                "audit.npz",
                "telemetry.npz",
                "events.jsonl",
                "score.json",
                "replay.json",
                "status.json",
            ]
        },
    )
    dest = out / f"seed{r.seed}.json"
    tmp = dest.with_suffix(".partial")
    tmp.write_text(json.dumps(outdata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(dest)
    return outdata


def write_movie(record, output, results, threads=6):
    r = record
    out = output / f"FMB_v6_装配全过程_种子{r.seed}.mp4"
    encoded = out.with_suffix(".unverified.mp4")
    if out.exists():
        return evidence(out, r, results)
    if encoded.exists():
        data = evidence(encoded, r, results, filename=out.name)
        encoded.replace(out)
        return data
    g = Graphics(r)
    now = time.perf_counter()
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    with tempfile.TemporaryDirectory(prefix="mux-", dir=output) as scratch:
        tmp = Path(scratch)
        meta = tmp / "chapters.ffmetadata"
        chapter_file(r, meta)
        x = tmp / out.name
        cmd = [
            exe,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-filter_threads",
            "2",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{W}x{H}",
            "-r",
            str(FPS),
            "-i",
            "pipe:0",
            "-f",
            "ffmetadata",
            "-i",
            str(meta),
            "-map",
            "0:v:0",
            "-map_metadata",
            "1",
            "-map_chapters",
            "1",
            "-an",
            "-vf",
            "scale=out_color_matrix=bt709,format=yuv420p",
            "-c:v",
            "libx264",
            "-threads",
            str(threads),
            "-g",
            "90",
            "-preset",
            "fast",
            "-crf",
            "17",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-movflags",
            "+faststart",
            str(x),
        ]
        print("RENDER", r.seed, g.scene.gpu, len(r.display), flush=True)
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            try:
                for j, i in enumerate(r.display):
                    frame = g.frame(int(i))
                    proc.stdin.write(memoryview(frame))
                    if (j + 1) % 2500 == 0:
                        print(
                            r.seed,
                            j + 1,
                            "of",
                            len(r.display),
                            round(time.perf_counter() - now, 1),
                            "s",
                            flush=True,
                        )
            finally:
                proc.stdin.close()
            check(proc.wait() == 0, "encoder exited abnormally")
        # Publish the validated index before aggregating the five films.
        # A failure during readback leaves the encoded file for inspection.
        x.replace(encoded)
        data = evidence(encoded, r, results, filename=out.name)
        encoded.replace(out)
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records", type=Path, required=True)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--select", nargs="+", type=int)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    ids = chosen(a.results)
    print("SELECTION", ids, flush=True)
    todo = ids if a.select is None else a.select
    check(len(set(todo)) == len(todo) and set(todo) <= set(ids), "unselected source")
    cv2.setNumThreads(1)
    for seed in todo:
        rec = Record(a.records / f"seed{seed}")
        data = write_movie(rec, a.output, a.results, a.threads)
        print("VERIFIED", seed, data["media"], data["stages"], flush=True)
    files = [a.results / "videos" / f"seed{i}.json" for i in ids]
    if all(f.exists() for f in files) and all(
        (a.output / f"FMB_v6_装配全过程_种子{i}.mp4").is_file() for i in ids
    ):
        film = [json.loads(f.read_text(encoding="utf-8")) for f in files]
        check(
            all(
                (a.output / d["filename"]).is_file() and digest(a.output / d["filename"]) == d["sha256"]
                for d in film
            ),
            "media digest",
        )
        info = dict(
            selection="Refresh the existing five seeds (11, 13, 14, 20, 28) if complete. Fill any vacancy with the longest other successful board. Sort by simulated duration.",
            films=film,
        )
        with tempfile.NamedTemporaryFile(
            "w", dir=a.results, suffix=".partial", delete=False, encoding="utf-8"
        ) as f:
            f.write(json.dumps(info, ensure_ascii=False, indent=2) + "\n")
        Path(f.name).replace(a.results / "videos.json")


if __name__ == "__main__":
    main()
