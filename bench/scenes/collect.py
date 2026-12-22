#!/usr/bin/env python3
"""Turns what run.py and record.mjs left into what the pages show.

    python3 collect.py --runs ../results/scenes.jsonl --scenes ../../docs/scenes --films frames --pictures ../../docs/img/scenes --leave-out lighthouse,city

Writes SCENES/scenes.json (prompts, times, tokens, errors) and, for every page that was filmed for more than a few frames, a looping picture. Needs Pillow.
"""

import argparse
import glob
import json
import os
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))


def picture(frames, target, size, fps, quality):
    ims = [Image.open(f).convert("RGB").resize(size, Image.LANCZOS) for f in frames]
    ims[0].save(target, save_all=True, append_images=ims[1:], duration=round(1000 / fps), loop=0, quality=quality, method=4)
    return target, os.path.getsize(target)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--runs", help="the lines run.py wrote (default: SCENES/runs.jsonl)")
    ap.add_argument("--films", required=True)
    ap.add_argument("--leave-out", default="", help="scenes that are not shown, separated by commas")
    ap.add_argument("--pictures")
    ap.add_argument("--size", default="480x300")
    ap.add_argument("--fps", type=float, default=12, help="the speed the pages were filmed at")
    ap.add_argument("--quality", type=int, default=55)
    o = ap.parse_args()
    prompts = json.load(open(os.path.join(HERE, "prompts.json"), encoding="utf-8"))
    runs = [json.loads(x) for x in open(o.runs or os.path.join(o.scenes, "runs.jsonl"), encoding="utf-8")]
    shown = {k: v for k, v in prompts["scenes"].items() if k not in o.leave_out.split(",")}
    runs = [r for r in runs if r["scene"] in shown]
    order = list(shown)
    runs.sort(key=lambda r: (order.index(r["scene"]), r["round"], r["model"]))
    for r in runs:
        f = os.path.join(o.films, f"{r['scene']}-{r['model']}-{r['round']}.json")
        if os.path.exists(f):
            seen = json.load(open(f, encoding="utf-8"))
            r.update({k: seen.get(k) for k in ("fps", "errors", "blocked", "failed") if seen.get(k)})
            r["moves"] = seen.get("different_frames", 0) > 1
    with open(os.path.join(o.scenes, "scenes.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(dict(prompts=shown, runs=runs), f, indent=1)
    if o.pictures:
        os.makedirs(o.pictures, exist_ok=True)
        size, todo = tuple(map(int, o.size.split("x"))), []
        for r in runs:
            name = f"{r['scene']}-{r['model']}-{r['round']}"
            frames = sorted(glob.glob(os.path.join(o.films, name, "*.png")))
            if len(frames) > 24:
                todo.append((frames, os.path.join(o.pictures, name + ".webp"), size, o.fps, o.quality))
        with ThreadPoolExecutor(4) as pool:
            for target, n in pool.map(lambda a: picture(*a), todo):
                print(f"{n / 1e6:5.2f} MB  {target}")


if __name__ == "__main__":
    main()
