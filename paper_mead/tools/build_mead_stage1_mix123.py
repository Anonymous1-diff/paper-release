#!/usr/bin/env python3
import argparse
import collections
import concurrent.futures as cf
import hashlib
import os
import random
import subprocess
from pathlib import Path


def discover_mp4(raw_root: Path, actors, view, levels):
    by_actor_level = collections.defaultdict(list)
    for actor in actors:
        base = raw_root / actor / "video" / view
        if not base.exists():
            continue
        for lv in levels:
            pattern = f"**/{lv}/*.mp4"
            files = sorted(base.glob(pattern))
            by_actor_level[(actor, lv)].extend(files)
    return by_actor_level


def balanced_pick(paths, per_bucket, seed):
    # bucket by emotion folder name (parent of level_x)
    emo = collections.defaultdict(list)
    for p in paths:
        try:
            emotion = p.parent.parent.name
        except Exception:
            emotion = "unknown"
        emo[emotion].append(p)

    rng = random.Random(seed)
    for k in emo:
        rng.shuffle(emo[k])

    order = sorted(emo.keys())
    out = []
    idx = {k: 0 for k in order}
    while len(out) < per_bucket and order:
        progressed = False
        for k in list(order):
            i = idx[k]
            if i < len(emo[k]):
                out.append(emo[k][i])
                idx[k] += 1
                progressed = True
                if len(out) >= per_bucket:
                    break
            else:
                order.remove(k)
        if not progressed:
            break

    return out


def make_clip_id(raw_root: Path, actor: str, mp4: Path):
    rel = mp4.relative_to(raw_root / actor)
    clip = str(rel).replace("/", "_")
    if clip.endswith(".mp4"):
        clip = clip[:-4]
    # rel starts with video_...
    return f"{actor}_{clip}"


def split_name(clip_id: str, test_ratio: int):
    h = int(hashlib.md5(clip_id.encode("utf-8")).hexdigest(), 16)
    return "test" if (h % test_ratio == 0) else "train"


def extract_one(task):
    mp4, out_dir, max_frames, size = task
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = list(out_dir.glob("*.jpg"))
    if len(existing) >= 2:
        return True, "skip"

    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(mp4),
        "-vf", f"scale={size}:{size}:force_original_aspect_ratio=decrease,pad={size}:{size}:(ow-iw)/2:(oh-ih)/2",
        "-frames:v", str(max_frames),
        str(out_dir / "%06d.jpg"),
    ]
    p = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    n = len(list(out_dir.glob("*.jpg")))
    if p.returncode != 0 or n < 2:
        for f in out_dir.glob("*.jpg"):
            f.unlink(missing_ok=True)
        try:
            out_dir.rmdir()
        except Exception:
            pass
        return False, f"fail:{mp4}"
    return True, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-root", default="data/mead/raw")
    ap.add_argument("--out-root", default="paper_mead/dataset/stage1_mead_frames_mix123_balanced_v1")
    ap.add_argument("--actors", default="M003,M005,M007,M009,M011,M012,M013,M022")
    ap.add_argument("--view", default="front")
    ap.add_argument("--levels", default="level_1,level_2,level_3")
    ap.add_argument("--clips-per-actor-level", type=int, default=120)
    ap.add_argument("--max-frames", type=int, default=40)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--test-ratio", type=int, default=10)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    raw_root = Path(args.raw_root)
    out_root = Path(args.out_root)
    (out_root / "train").mkdir(parents=True, exist_ok=True)
    (out_root / "test").mkdir(parents=True, exist_ok=True)

    actors = [x.strip() for x in args.actors.split(",") if x.strip()]
    levels = [x.strip() for x in args.levels.split(",") if x.strip()]

    by_actor_level = discover_mp4(raw_root, actors, args.view, levels)

    selected = []
    for actor in actors:
        for lv in levels:
            src = by_actor_level.get((actor, lv), [])
            picks = balanced_pick(src, args.clips_per_actor_level, seed=args.seed + hash((actor, lv)) % 100000)
            selected.extend((actor, p) for p in picks)
            print(f"[select] {actor} {lv}: total={len(src)} picked={len(picks)}")

    tasks = []
    for actor, mp4 in selected:
        cid = make_clip_id(raw_root, actor, mp4)
        split = split_name(cid, args.test_ratio)
        out_dir = out_root / split / cid
        tasks.append((mp4, out_dir, args.max_frames, args.size))

    print(f"[build] tasks={len(tasks)} workers={args.workers} out={out_root}")

    ok = 0
    fail = 0
    skip = 0
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(extract_one, t) for t in tasks]
        for i, fu in enumerate(cf.as_completed(futs), 1):
            s, msg = fu.result()
            if s and msg == "skip":
                skip += 1
            elif s:
                ok += 1
            else:
                fail += 1
            if i % 200 == 0:
                print(f"[progress] {i}/{len(futs)} ok={ok} skip={skip} fail={fail}")

    n_train = len([d for d in (out_root / "train").iterdir() if d.is_dir()])
    n_test = len([d for d in (out_root / "test").iterdir() if d.is_dir()])
    print(f"[done] train={n_train} test={n_test} ok={ok} skip={skip} fail={fail}")


if __name__ == "__main__":
    main()
