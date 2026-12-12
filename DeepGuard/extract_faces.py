"""
STEP 3 — extract face crops (originals + WhatsApp copies) and save them to Drive  [FACE branch]
=================================================================================
For each video in a dataset's manifest, and for each version of it (orig, wa_sd, wa_hd):
20 frames spread over the video -> largest face -> square crop 224x224 -> JPG.

    <WORK>/cache/<dataset>/<version>/<video_id>/000.jpg ... 019.jpg
    <WORK>/cache/<dataset>/index.json      one record per video, listing its versions

Then the whole <dataset> cache is packed into Drive outputs/face_cache/<dataset>.tar,
so the next Colab session restores it in minutes instead of re-extracting (--restore).

Usage:
    python extract_faces.py --dataset df26             # extract + save to Drive
    python extract_faces.py --dataset all
    python extract_faces.py --restore all              # new session: bring saved caches back
    python extract_faces.py --import_old /content/old/deepfake_v1/cache/celeb
                       # reuse Celeb-DF faces extracted by the OLD package (originals only)
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

from config import CFG, ensure_dirs, cache_up_to_date, CACHE_RULES
from faces import FaceDetector, read_frames, crops_from_frames
from prepare_data import read_manifest, celeb_person, safe
from whatsapp_sim import wa_path

from utils import tqdm
VERSIONS = ("orig", "wa_sd", "wa_hd", "wa_fwd")


def index_path(ds: str) -> Path:
    return CFG.CACHE / ds / "index.json"


def save_index(ds: str, records, skipped, stamp: bool = True):
    p = index_path(ds)
    p.parent.mkdir(parents=True, exist_ok=True)
    d = {"dataset": ds, "videos": records, "skipped": skipped}
    if stamp:                                    # which WhatsApp copies this cache was made with
        d["wa_mode"] = CFG.WA_MODE.get(ds, "none")
        if CACHE_RULES.get(ds):
            d["rule"] = CACHE_RULES[ds]
        d["v3"] = True                           # index rebuilt from a v3 manifest (splits, categories)
    p.write_text(json.dumps(d, indent=1))


def load_index_raw(ds: str):
    p = index_path(ds)
    return json.loads(p.read_text()) if p.exists() else None


# ------------------------------------------------------------------ extraction
def extract(ds: str, decode_threads: int = 4) -> bool:
    rows = read_manifest(ds)
    if rows is None:
        print(f"{ds}: no manifest - run step 1 first")
        return False
    tasks = []                                   # (row, version, video path, out dir)
    for r in rows:
        for ver in VERSIONS:
            src = CFG.DATA / r["path"] if ver == "orig" else wa_path(ds, ver, r["video_id"])
            if ver != "orig" and not src.exists():
                continue
            tasks.append((r, ver, src, CFG.CACHE / ds / ver / r["video_id"]))
    detector = FaceDetector(CFG.DEVICE, CFG.DETECT_MAX_SIDE)
    print(f"{ds}: {len(rows)} videos, {len(tasks)} versions to process | detector={detector.kind} on {CFG.DEVICE}")
    if detector.kind != "mtcnn":
        print("  WARNING: facenet-pytorch not installed -> weaker Haar detector. "
              "Install with: pip install facenet-pytorch --no-deps")

    old = load_index_raw(ds)
    stats_by = {}                                # (video_id, version) -> stats
    if old:                                      # keep stats of folders already extracted
        for rec in old["videos"]:
            for ver, d in rec["variants"].items():
                stats_by[(rec["video_id"], ver)] = d

    def todo(t):
        r, ver, src, out = t
        return not (out.exists() and len(list(out.glob("*.jpg"))) >= CFG.SEQ_LEN
                    and (r["video_id"], ver) in stats_by)

    pending = [t for t in tasks if todo(t)]
    print(f"  {len(tasks) - len(pending)} already extracted, {len(pending)} to do")
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=decode_threads) as ex:
        q = deque()
        it = iter(pending)
        for _ in range(decode_threads * 2):                     # bounded prefetch of decoded frames
            t = next(it, None)
            if t is None:
                break
            q.append((t, ex.submit(read_frames, t[2], CFG.FRAMES_PER_VIDEO)))
        bar = tqdm(total=len(pending), desc=f"faces {ds}")
        while q:
            (r, ver, src, out), fut = q.popleft()
            t = next(it, None)
            if t is not None:
                q.append((t, ex.submit(read_frames, t[2], CFG.FRAMES_PER_VIDEO)))
            try:
                frames, info = fut.result()
                crops, st = crops_from_frames(frames, detector.detect(frames), CFG.FACE_MARGIN, CFG.FACE_SIZE) \
                    if frames else ([], {"n_frames": 0, "n_detected": 0, "face_px": 0})
            except Exception as e:                                   # unreadable file
                crops, st, info = [], {"n_frames": 0, "n_detected": 0, "face_px": 0, "error": str(e)[:120]}, {}
            if out.exists():
                shutil.rmtree(out)
            out.mkdir(parents=True, exist_ok=True)
            for i, c in enumerate(crops):
                cv2.imwrite(str(out / f"{i:03d}.jpg"), cv2.cvtColor(c, cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
            stats_by[(r["video_id"], ver)] = {"dir": str(out.relative_to(CFG.CACHE)), "n": len(crops),
                                              "n_detected": st["n_detected"], "face_px": st["face_px"],
                                              "duration_s": round(info.get("duration_s", 0.0), 2)}
            bar.update(1)
        bar.close()

    records, skipped = [], []
    for r in rows:
        variants = {}
        for ver in VERSIONS:
            st = stats_by.get((r["video_id"], ver))
            if st and st["n"] >= CFG.SEQ_LEN and st["n_detected"] > 0:
                variants[ver] = st
        if "orig" not in variants:
            skipped.append({"video_id": r["video_id"], "reason": "no usable face in the original video"})
            continue
        records.append({k: v for k, v in r.items() if k != "path"} | {"label": int(r["label"]),
                       "holdout": int(r.get("holdout") or 0), "source": r["path"], "variants": variants})
    save_index(ds, records, skipped)
    n_real = sum(x["label"] == 0 for x in records)
    small = sum(1 for x in records if 0 < x["variants"]["orig"]["face_px"] < CFG.MIN_FACE_PX)
    print(f"  index: {len(records)} videos ({n_real} real / {len(records) - n_real} fake), "
          f"skipped {len(skipped)} with no face, {small} with faces under {CFG.MIN_FACE_PX}px "
          f"| {(time.time() - t0) / 60:.1f} min")
    for s in skipped[:10]:
        print(f"  SKIPPED  {s['video_id']}: {s['reason']}")
    return True


# ------------------------------------------------------------------ import the old package's Celeb-DF faces
def import_old(old_dir: Path) -> bool:
    """Old layout: <old>/index.json (list of {dir, label, source, split}) + <old>/<label>/<name>/*.jpg"""
    idx = old_dir / "index.json"
    if not idx.exists():
        print(f"no index.json in {old_dir}")
        return False
    old = json.loads(idx.read_text())
    records, skipped = [], []
    for r in tqdm(old, desc="import old celeb"):
        src = r["source"].replace("\\", "/")
        folder, stem = src.split("/")[-2], Path(src).stem
        name = r["dir"].replace("\\", "/").split("/")[-1]
        old_frames = old_dir / str(r["label"]) / name
        if not old_frames.exists():
            skipped.append({"video_id": name, "reason": "folder missing"})
            continue
        vid = safe(f"{folder}__{stem}")
        dst = CFG.CACHE / "celeb" / "orig" / vid
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(old_frames, dst)
        n = len(list(dst.glob("*.jpg")))
        if n < CFG.SEQ_LEN:
            skipped.append({"video_id": vid, "reason": f"only {n} frames"})
            continue
        records.append({"video_id": vid, "label": int(r["label"]), "group": celeb_person(folder, stem),
                        "split": r.get("split", "train"), "scenario": folder, "generator": "",
                        "source": src, "variants": {"orig": {"dir": str(dst.relative_to(CFG.CACHE)), "n": n,
                                                            "n_detected": n, "face_px": 0, "duration_s": 0}}})
    save_index("celeb", records, skipped, stamp=False)
    print(f"imported {len(records)} Celeb-DF videos (originals only; WhatsApp versions come from the "
          f"frame-level compression augmentation), skipped {len(skipped)}")
    return True


# ------------------------------------------------------------------ save / restore caches on Drive
def save_to_drive(ds: str):
    src = CFG.CACHE / ds
    if not index_path(ds).exists():
        return
    CFG.SAVED_CACHE.mkdir(parents=True, exist_ok=True)
    tmp = Path("/tmp") / f"{ds}.tar"
    print(f"  packing {src} ...")
    subprocess.run(["tar", "-cf", str(tmp), "-C", str(CFG.CACHE), ds], check=True)
    dst = CFG.SAVED_CACHE / f"{ds}.tar"
    print(f"  copying to Drive: {dst} ({tmp.stat().st_size / 1e9:.2f} GB)")
    shutil.copy(tmp, dst)
    tmp.unlink()


def _untar(tar: Path, label: str) -> bool:
    CFG.CACHE.mkdir(parents=True, exist_ok=True)
    print(f"{tar.stem}: restoring {label} {tar.name} ({tar.stat().st_size / 1e9:.2f} GB) ...")
    local = Path("/tmp") / f"restore_{tar.name}"
    shutil.copy(tar, local)                              # one big sequential read from Drive
    subprocess.run(["tar", "-xf", str(local), "-C", str(CFG.CACHE)], check=True)
    local.unlink()
    return True


def restore_from_drive(ds: str) -> bool:
    """Bring this dataset's saved face crops (My Drive/DeepGuard_v3/caches/faces/<ds>.tar) back to local disk."""
    if index_path(ds).exists():
        print(f"{ds}: cache already on local disk")
        return True
    own = CFG.SAVED_CACHE / f"{ds}.tar"
    if not own.exists():
        print(f"{ds}: no saved face crops yet - steps 1-3 will make them")
        return False
    _untar(own, "saved")
    print(f"  ok: {len(json.loads(index_path(ds).read_text())['videos'])} videos")
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", help="any dataset key in config.DATASET_FOLDERS | all  (was: celeb | df26 | dfd | dforensics | df26_unseen | wa_real | extra_real | "
                                      "real_pool | real_check | all")
    ap.add_argument("--restore", help="dataset name or 'all': restore saved caches from Drive")
    ap.add_argument("--import_old", type=Path, help="old package's cache/celeb folder")
    ap.add_argument("--no_save", action="store_true", help="do not pack the cache to Drive")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    ensure_dirs()
    if args.restore:
        names = CFG.DATASETS if args.restore == "all" else [args.restore]
        for ds in names:
            restore_from_drive(ds)
        return
    if args.import_old:
        ok = import_old(args.import_old)
        if ok and not args.no_save:
            save_to_drive("celeb")
        sys.exit(0 if ok else 1)
    if not args.dataset:
        sys.exit("give --dataset, --restore or --import_old")
    if args.dataset == "all":
        names = [d for d in CFG.DATASETS if read_manifest(d) is not None
                 and (args.force or not cache_up_to_date(d))]
        if not names:
            print("nothing to extract: every uploaded dataset already has faces (use --force to redo)")
    else:
        names = [args.dataset]
    ok = True
    for ds in names:
        good = extract(ds, args.threads)
        ok &= good
        if good and not args.no_save:
            save_to_drive(ds)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
