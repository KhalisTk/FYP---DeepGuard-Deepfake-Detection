"""
import_previous.py — copy everything v3 needs from v1 and v2 into My Drive/DeepGuard_v3 (ONCE)
================================================================================================
After this, DeepGuard_v3 is self-contained: v3 never reads My Drive/DeepGuard or DeepGuard_v2 again,
and nothing in v1 / v2 is changed (they are only read).

What is copied (skipped when the same file is already there, so reruns are quick):
  datasets/celeb_df_v2.zip            <- v1 Celeb-DF v2 zip (or the folder v1's celebdf.path points to)
  datasets/df26/                      <- v1 raw/df26                 (DF26 training clips)
  datasets/df26_unseen_generators/    <- v1 raw/df26_unseen          (if v1 has it)
  datasets/dfd_google/                <- v2 raw/dfd                  (DFD fakes + Kaggle reals + TEST VID copies)
  datasets/deeperforensics/           <- v2 raw/deeperforensics      (if any)
  datasets/real_videos_train/         <- v2 raw/extra_real           (RAVDESS 01-12 + LAV-DF)
  datasets/real_videos_extra/         <- v2 raw/real_pool            (LAV-DF)
  datasets/real_videos_check/         <- v2 raw/real_check           (RAVDESS 13-24 + own)
  datasets/own_whatsapp_test/         <- v1/v2 raw/whatsapp_test     (if any)
  caches/faces/<set>.tar              <- v2 (else v1) saved face crops: no face re-extraction for these
  models/face_model_v2.pt             <- v2 outputs/checkpoints/deepguard_final.pt   (v3's FACE branch)
  models/face_model_v2_thresholds.json<- v2 outputs/thresholds.json
  models/face_model_v1.pt (+ thresholds) <- v1, only to compare v1 / v2 / v3 in the report
  results/v2_face_df26_out_of_fold/   <- v2's DF26 out-of-fold scores (fusion uses these for DF26:
                                         v2's final model trained on all DF26 people)

Usage:
    python import_previous.py            # copy what is missing
    python import_previous.py --list     # only show what would be copied and how big it is
"""
import argparse
import shutil
import subprocess
from pathlib import Path

from config import CFG, DATASET_FOLDERS, ensure_dirs


def size_gb(p: Path) -> float:
    if p.is_file():
        return p.stat().st_size / 1e9
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e9


def has_videos(p: Path) -> bool:
    return p.is_dir() and next((f for f in p.rglob("*") if f.suffix.lower() in CFG.VIDEO_EXTS), None) is not None


def copy(src: Path, dst: Path, dry: bool) -> str:
    if not src.exists():
        return "not found"
    gb = size_gb(src)
    if dry:
        return f"would copy {gb:.2f} GB"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_file():
        if dst.exists() and dst.stat().st_size == src.stat().st_size:
            return "already there"
        tmp = dst.with_name(dst.name + ".part")
        shutil.copyfile(src, tmp)
        tmp.replace(dst)
        return f"copied {gb:.2f} GB"
    dst.mkdir(parents=True, exist_ok=True)
    if shutil.which("rsync"):
        subprocess.run(["rsync", "-a", "--size-only", f"{src}/", f"{dst}/"], check=True)
    else:
        shutil.copytree(src, dst, dirs_exist_ok=True)
    return f"synced folder {gb:.2f} GB"


def celeb_source():
    """v1's Celeb-DF: a zip in raw/, or wherever raw/celebdf.path (written by v1's get_celebdf.py) points."""
    raw = CFG.V1 / "raw"
    for name in ("celebdf.zip", "Celeb-DF-v2.zip", "celeb_df_v2.zip"):
        if (raw / name).exists():
            return raw / name
    for ptr in (raw / "celebdf.path",):
        if ptr.exists():
            t = Path(ptr.read_text().strip())
            if t.exists():
                return t
    if has_videos(raw / "celebdf"):
        return raw / "celebdf"
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    ensure_dirs()
    v1raw, v2raw = CFG.V1 / "raw", CFG.V2 / "raw"
    D = lambda ds: CFG.RAW / DATASET_FOLDERS[ds]
    jobs = []
    c = celeb_source()
    if c is not None:
        jobs.append(("Celeb-DF v2", c, (CFG.RAW / "celeb_df_v2.zip") if c.is_file() else D("celeb")))
    else:
        print("Celeb-DF v2: not found in My Drive/DeepGuard/raw - put Celeb-DF-v2.zip into "
              f"{CFG.RAW}/celeb_df_v2.zip yourself")
    jobs += [("DF26", v1raw / "df26", D("df26")),
             ("DF26 unseen generators", v1raw / "df26_unseen", D("df26_unseen")),
             ("DFD", v2raw / "dfd", D("dfd")),
             ("DeeperForensics", v2raw / "deeperforensics", D("dforensics")),
             ("real videos: training", v2raw / "extra_real", D("extra_real")),
             ("real videos: extra", v2raw / "real_pool", D("real_pool")),
             ("real videos: check", v2raw / "real_check", D("real_check"))]
    for root in (v2raw, v1raw):
        if has_videos(root / "whatsapp_test"):
            jobs.append(("own WhatsApp test videos", root / "whatsapp_test", D("wa_real")))
            break
    # face crops (v2 first: it has the forwarded DF26 copies and the new real sets)
    for ds in ("celeb", "df26", "dfd", "extra_real", "real_pool", "real_check", "df26_unseen", "wa_real"):
        src = next((p for p in (CFG.V2 / "outputs" / "face_cache" / f"{ds}.tar",
                                CFG.V1 / "outputs" / "face_cache" / f"{ds}.tar") if p.exists()), None)
        if src:
            jobs.append((f"face crops: {ds}", src, CFG.SAVED_CACHE / f"{ds}.tar"))
    v2o, v1o = CFG.V2 / "outputs", CFG.V1 / "outputs"
    jobs += [("FACE model (v2)", v2o / "checkpoints" / "deepguard_final.pt", CFG.CKPT / "face_model_v2.pt"),
             ("FACE model thresholds (v2)", v2o / "thresholds.json", CFG.CKPT / "face_model_v2_thresholds.json"),
             ("v1 model (comparison only)", v1o / "checkpoints" / "deepguard_final.pt", CFG.CKPT / "face_model_v1.pt"),
             ("v1 thresholds", v1o / "thresholds.json", CFG.CKPT / "face_model_v1_thresholds.json")]
    for v in ("orig", "wa_sd", "wa_hd", "wa_fwd"):
        jobs.append((f"v2 DF26 out-of-fold scores [{v}]", v2o / "results" / "finetune" / f"oof_after_{v}.json",
                     CFG.RESULTS / "v2_face_df26_out_of_fold" / f"oof_after_{v}.json"))
    total = 0.0
    for name, src, dst in jobs:
        res = copy(src, dst, args.list)
        print(f"  {name:<36} {res:<22} -> {dst.relative_to(CFG.DRIVE) if str(dst).startswith(str(CFG.DRIVE)) else dst}")
        if res.startswith(("copied", "would", "synced")):
            total += float(res.split()[-2])
    print(f"\n{'would copy' if args.list else 'copied'} {total:.1f} GB in total into {CFG.DRIVE}")
    missing = [n for n, s, d in jobs if not s.exists() and n in ("FACE model (v2)", "DF26")]
    if missing:
        print("MISSING (v3 needs these): " + ", ".join(missing) + " - check that v2 finished and Drive is mounted")


if __name__ == "__main__":
    main()
