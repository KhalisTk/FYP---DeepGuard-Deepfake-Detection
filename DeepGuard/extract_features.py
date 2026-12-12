"""
STEP 4 — motion + appearance features for every video version, saved to Drive   [MOTION + APPEARANCE branches]
================================================================================================================
For each video in a dataset's manifest and each version (orig, wa_sd, wa_hd, wa_fwd - whichever exist):
features.py -> 16 person crops at 8 fps -> 15 optical-flow images (one .jpg strip) + 16 CLIP embeddings (.npy)

    <WORK>/features/<dataset>/<version>/<video_id>.jpg    flow strip (motion branch input)
    <WORK>/features/<dataset>/<version>/<video_id>.npy    CLIP embeddings (appearance branch input)
    <WORK>/features/<dataset>/index.json                  one record per video (+ split, category, ...)
Then packed into My Drive/DeepGuard_v3/caches/features/<dataset>.tar (--restore brings it back next session).
Incremental: versions already in the index are not redone. Different feature settings (config.feature_key)
-> everything is redone for that dataset.

Usage:
    python extract_features.py --dataset all
    python extract_features.py --dataset ffpp
    python extract_features.py --restore all
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from config import CFG, ensure_dirs, feature_key, features_up_to_date
from features import FeatureExtractor, read_frames_timed
from prepare_data import read_manifest
from whatsapp_sim import wa_path
from utils import tqdm

SETTING_KEYS = ("CLIP_FRAMES", "CLIP_FPS", "FEAT_MAX_SIDE", "CROP_SIZE", "PERSON_DETECTOR", "PERSON_MIN_SCORE",
                "PERSON_MARGIN", "FLOW_METHOD", "FLOW_CLIP", "CLIP_MODEL")


def feat_settings() -> dict:
    return {k: getattr(CFG, k) for k in SETTING_KEYS}


def index_path(ds):
    return CFG.FEATS / ds / "index.json"


def load_index_raw(ds):
    p = index_path(ds)
    return json.loads(p.read_text()) if p.exists() else None


def extract(ds: str, fx: FeatureExtractor, threads: int = 4) -> bool:
    rows = read_manifest(ds)
    if rows is None:
        print(f"{ds}: no manifest - run step 1 first")
        return False
    old = load_index_raw(ds)
    if old and old.get("feature_key") != feature_key():
        print(f"{ds}: feature settings changed - redoing all of it")
        shutil.rmtree(CFG.FEATS / ds, ignore_errors=True)
        old = None
    have = {}
    if old:
        for rec in old["videos"]:
            for ver, d in rec["variants"].items():
                have[(rec["video_id"], ver)] = d
    tasks = []
    for r in rows:
        for ver in CFG.FEAT_VERSIONS:
            src = CFG.DATA / r["path"] if ver == "orig" else wa_path(ds, ver, r["video_id"])
            if (r["video_id"], ver) in have or not src.exists():
                continue
            tasks.append((r, ver, src))
    print(f"{ds}: {len(rows)} videos, {len(tasks)} versions to process "
          f"({len(have)} already done) | flow={CFG.FLOW_METHOD} clip={CFG.CLIP_MODEL} on {CFG.DEVICE}")
    t0, fails = time.time(), 0
    with ThreadPoolExecutor(max_workers=threads) as ex:
        q, it = deque(), iter(tasks)
        for _ in range(threads * 2):
            t = next(it, None)
            if t is None:
                break
            q.append((t, ex.submit(read_frames_timed, t[2], CFG.CLIP_FRAMES, CFG.CLIP_FPS, CFG.FEAT_MAX_SIDE)))
        bar = tqdm(total=len(tasks), desc=f"features {ds}")
        while q:
            (r, ver, src), fut = q.popleft()
            t = next(it, None)
            if t is not None:
                q.append((t, ex.submit(read_frames_timed, t[2], CFG.CLIP_FRAMES, CFG.CLIP_FPS, CFG.FEAT_MAX_SIDE)))
            try:
                frames, info = fut.result()
                f = fx(src, frames, info)
            except Exception as e:
                f = {"ok": False, "error": str(e)[:120]}
            bar.update(1)
            if not f.get("ok"):
                fails += 1
                continue
            d = CFG.FEATS / ds / ver
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{r['video_id']}.jpg").write_bytes(f["flow_strip"])
            np.save(d / f"{r['video_id']}.npy", f["clip"])
            have[(r["video_id"], ver)] = {"flow": f"{ds}/{ver}/{r['video_id']}.jpg",
                                          "clip": f"{ds}/{ver}/{r['video_id']}.npy",
                                          "person": bool(f["person"]),
                                          "duration_s": round(f["info"].get("duration_s", 0.0), 2)}
        bar.close()
    records = []
    for r in rows:
        variants = {v: have[(r["video_id"], v)] for v in CFG.FEAT_VERSIONS if (r["video_id"], v) in have}
        if "orig" in variants or variants:
            records.append({k: v for k, v in r.items() if k != "path"} | {
                "label": int(r["label"]), "holdout": int(r.get("holdout") or 0), "source": r["path"],
                "variants": variants})
    index_path(ds).parent.mkdir(parents=True, exist_ok=True)
    index_path(ds).write_text(json.dumps({"dataset": ds, "videos": records, "wa_mode": CFG.WA_MODE.get(ds, "none"),
                                          "feature_key": feature_key(), "settings": feat_settings()}, indent=1))
    n_person = sum(1 for r in records if r["variants"].get("orig", {}).get("person"))
    print(f"  index: {len(records)} videos | person found in {n_person} | {fails} versions failed "
          f"| {(time.time() - t0) / 60:.1f} min")
    return True


def save_to_drive(ds):
    if not index_path(ds).exists():
        return
    CFG.SAVED_FEATS.mkdir(parents=True, exist_ok=True)
    tmp = Path("/tmp") / f"feat_{ds}.tar"
    subprocess.run(["tar", "-cf", str(tmp), "-C", str(CFG.FEATS), ds], check=True)
    print(f"  saving {ds} features to Drive ({tmp.stat().st_size / 1e9:.2f} GB) ...")
    shutil.copy(tmp, CFG.SAVED_FEATS / f"{ds}.tar")
    tmp.unlink()


def restore(ds) -> bool:
    if index_path(ds).exists():
        print(f"{ds}: features already on local disk")
        return True
    tar = CFG.SAVED_FEATS / f"{ds}.tar"
    if not tar.exists():
        print(f"{ds}: no saved features yet - step 4 will make them")
        return False
    local = Path("/tmp") / f"restore_feat_{ds}.tar"
    shutil.copy(tar, local)
    CFG.FEATS.mkdir(parents=True, exist_ok=True)
    subprocess.run(["tar", "-xf", str(local), "-C", str(CFG.FEATS)], check=True)
    local.unlink()
    print(f"{ds}: restored {len(json.loads(index_path(ds).read_text())['videos'])} videos' features")
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset")
    ap.add_argument("--restore")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--no_save", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    ensure_dirs()
    if args.restore:
        for ds in (CFG.DATASETS if args.restore == "all" else [args.restore]):
            restore(ds)
        return
    if not args.dataset:
        sys.exit("give --dataset or --restore")
    names = [d for d in CFG.DATASETS if read_manifest(d) is not None and (args.force or not features_up_to_date(d))] \
        if args.dataset == "all" else [args.dataset]
    if not names:
        print("nothing to do: every dataset with a manifest already has its features")
        return
    fx = FeatureExtractor(feat_settings(), CFG.DEVICE)
    ok = True
    for ds in names:
        good = extract(ds, fx, args.threads)
        ok &= good
        if good and not args.no_save:
            save_to_drive(ds)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
