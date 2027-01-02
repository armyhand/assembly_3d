"""Extract a deflection frame and matching insets from the verified films."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from report.charts import DIR, HERE
from tools.movie_timeline import half_arc
from tools.v6_evidence import rows
from tools.v6_results import digest, load, require


def matching(directory, films):
    movie = next(m for m in films if m["seed"] == 28)
    path = directory / movie["filename"]
    require(digest(path) == movie["sha256"], "match video and record differ")
    updates = rows(DIR / movie["map_checks"]["file"])
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 3])
    tiles = []
    try:
        for step in (103, 138, 142):
            e = next(m for m in updates if m["target"] and m["step"] == step and m["new_fit"])
            frame = e["score_frame"]
            require(cap.set(cv2.CAP_PROP_POS_FRAMES, frame), "cannot seek match panel")
            ok, image = cap.read()
            require(ok and abs(cap.get(cv2.CAP_PROP_POS_FRAMES) - frame - 1) < 0.01, "wrong panel")
            tiles.append(image[160:590, 24:330])
    finally:
        cap.release()
    gap = np.full((430, 12, 3), 255, dtype=np.uint8)
    cases = np.hstack((tiles[0], gap, tiles[1], gap, tiles[2]))
    target = HERE / "figures" / "match_examples.png"
    require(cv2.imwrite(str(target), cases), "cannot save match examples")
    print(movie["seed"], target.name)


def still(directory, frame=None):
    films = load(DIR / "videos.json")["films"]
    require(len(films) == 5, "film selection")
    movie = films[2]
    path = directory / movie["filename"]
    require(digest(path) == movie["sha256"], "video and record differ")
    with np.load(DIR / movie["coverage_map"], allow_pickle=False) as idx:
        stage = idx["phase"]
        a, b = idx["segment_output_first"], idx["segment_output_last"]
        pick = np.flatnonzero((stage == "N4") & (np.diff(idx["segment_source_edges"]) >= 100))
        require(len(pick) > 0, "no full N4 in film")
        if frame is None:
            i = int(pick[len(pick) // 2])
            turn = half_arc("N4", idx["kind"][i]) - 1
            frame = int(np.searchsorted(idx["first"], idx["segment_source_edges"][i] + turn))
        k = int(np.searchsorted(a, frame, side="right") - 1)
        require(k >= 0 and frame <= b[k] and stage[k] == "N4", "expected an N4 display frame")
        stamp = idx["stamp_s"][frame]
        source = int(idx["first"][frame])
    cap = cv2.VideoCapture(str(path))
    try:
        require(cap.set(cv2.CAP_PROP_POS_FRAMES, frame), "cannot seek film")
        ok, image = cap.read()
        require(ok and abs(cap.get(cv2.CAP_PROP_POS_FRAMES) - frame - 1) < 0.01, "incorrect frame")
    finally:
        cap.release()
    target = HERE / "figures" / "replay.jpg"
    require(cv2.imwrite(str(target), image, [cv2.IMWRITE_JPEG_QUALITY, 96]), "cannot save still")
    print(movie["seed"], frame, source, stamp, target.name)
    matching(directory, films)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--media", type=Path, default=HERE.parent.parent)
    parser.add_argument("--frame", type=int)
    args = parser.parse_args()
    still(args.media, args.frame)
