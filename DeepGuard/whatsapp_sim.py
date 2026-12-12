"""
STEP 2 — make WhatsApp-style copies of every video
====================================================
WhatsApp re-encodes videos before delivering them. The WhatsApp Cloud API accepts
only H.264 video (+ AAC audio), and Android clients reject the H.264 "High" profile
and B-frames; files are limited to 16 MB. Two profiles imitate what a bot receives:

    wa_sd  "standard" send : short side <= 480 px, strong compression (CRF 28-33, <= 1 Mbit/s)
    wa_hd  "HD" send       : short side <= 720 px, lighter compression (CRF 23-27, <= 2.5 Mbit/s)

    wa_fwd "forwarded"     : the 480p send encoded a SECOND time, as happens at every forward

All: H.264 Main profile, no B-frames, yuv420p, audio dropped (the model ignores audio).
The exact CRF per video is picked deterministically from its id, so every video gets a
slightly different quality (like real senders) and re-runs give identical files.

Output: <WORK>/whatsapp/<dataset>/<wa_sd|wa_hd|wa_fwd>/<video_id>.mp4   (resumable)
Copies whose faces are already in the face cache are not made again (e.g. after a Colab restart).

Usage:
    python whatsapp_sim.py --dataset df26
    python whatsapp_sim.py --dataset all
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from config import CFG, ensure_dirs, wa_variants, cache_up_to_date, features_up_to_date
from prepare_data import read_manifest

from utils import tqdm

def _pick(video_id: str, salt: str, lo: int, hi: int) -> int:
    h = int(hashlib.md5(f"{video_id}:{salt}".encode()).hexdigest(), 16)
    return lo + h % (hi - lo + 1)


def variants_for(ds: str, video_id: str):
    return wa_variants(ds, video_id)


def wa_path(ds: str, variant: str, video_id: str) -> Path:
    return CFG.WA / ds / variant / f"{video_id}.mp4"


def _ffmpeg(src: Path, out: Path, p: dict, crf: int):
    s = p["short_side"]
    # shrink so the SHORT side is at most s (never upscale); even dimensions for H.264
    vf = (f"scale='if(gt(iw,ih),-2,min({s},iw))':'if(gt(iw,ih),min({s},ih),-2)'")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-vf", vf,
           "-c:v", "libx264", "-profile:v", "main", "-bf", "0", "-pix_fmt", "yuv420p",
           "-preset", "veryfast", "-crf", str(crf), "-maxrate", p["maxrate"], "-bufsize", p["bufsize"],
           "-threads", "2", "-an", "-movflags", "+faststart", str(out)]
    return subprocess.run(cmd, capture_output=True, text=True)


def encode(src: Path, dst: Path, variant: str, video_id: str) -> str:
    p = CFG.WA_PROFILES[variant]
    passes = p.get("passes", 1)
    tmp = dst.with_suffix(".part.mp4")
    cur = src
    for k in range(passes):                    # wa_fwd: encoded twice, each time with its own quality
        crf = _pick(video_id, variant if k == 0 else f"{variant}:{k}", *p["crf"])
        out = tmp if k == passes - 1 else dst.with_suffix(f".pass{k}.mp4")
        r = _ffmpeg(cur, out, p, crf)
        if cur != src:
            cur.unlink(missing_ok=True)
        if r.returncode != 0 or not out.exists() or out.stat().st_size == 0:
            out.unlink(missing_ok=True)
            tmp.unlink(missing_ok=True)
            return f"FAILED {src.name}: {r.stderr.strip()[:200]}"
        cur = out
    tmp.replace(dst)
    mb = dst.stat().st_size / 1e6
    return f"over16 {dst.name} {mb:.1f}MB" if mb > CFG.WA_MAX_MB else "ok"


def run(ds: str, workers: int) -> bool:
    rows = read_manifest(ds)
    if rows is None:
        print(f"{ds}: no manifest - run step 1 first")
        return False
    # a copy is only skipped when BOTH its face crops and its motion/appearance features are already made
    import json
    def _have(idx):
        out = set()
        if idx.exists():
            for rec in json.loads(idx.read_text())["videos"]:
                out |= {(rec["video_id"], v) for v in rec["variants"]}
        return out
    done_in_cache = _have(CFG.CACHE / ds / "index.json") & _have(CFG.FEATS / ds / "index.json")
    jobs = []
    for r in rows:
        for v in variants_for(ds, r["video_id"]):
            dst = wa_path(ds, v, r["video_id"])
            if (dst.exists() and dst.stat().st_size > 0) or (r["video_id"], v) in done_in_cache:
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            jobs.append((CFG.DATA / r["path"], dst, v, r["video_id"]))
    total = sum(len(variants_for(ds, r["video_id"])) for r in rows)
    print(f"{ds}: {total} WhatsApp copies needed, {total - len(jobs)} already done or in the face cache, making {len(jobs)} "
          f"with {workers} parallel encoders")
    if not jobs:
        return True
    fails, big = [], []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(encode, *j) for j in jobs]
        for f in tqdm(as_completed(futs), total=len(futs), desc=f"whatsapp {ds}"):
            res = f.result()
            if res.startswith("FAILED"):
                fails.append(res)
            elif res.startswith("over16"):
                big.append(res)
    if big:
        print(f"  note: {len(big)} copies are above WhatsApp's 16 MB limit (long videos); kept anyway, "
              f"e.g. {big[0]}")
    for f in fails[:10]:
        print("  " + f)
    print(f"  done: {len(jobs) - len(fails)} made, {len(fails)} failed")
    return not fails


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="celeb | df26 | dfd | dforensics | df26_unseen | wa_real | "
                                                     "extra_real | real_pool | real_check | all")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg not found (on Colab it is pre-installed; locally install it and add it to PATH)")
    ensure_dirs()
    todo = list(CFG.DATASETS) if args.dataset == "all" else [args.dataset]
    ok = True
    for ds in todo:
        if args.dataset == "all" and (read_manifest(ds) is None or (cache_up_to_date(ds) and features_up_to_date(ds) and not args.force)):
            continue
        ok &= run(ds, args.workers)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
