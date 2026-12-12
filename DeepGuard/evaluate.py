"""
STEP 7 — EVALUATE on the TEST videos: v1 vs v2 vs v3, by group -> REPORT_v3.md, CSVs, ROC curves
==================================================================================================
Only TEST videos (people never trained on; held-out generators; test-only sets). Each model answers with its
own thresholds: v1 and v2 = face only (no face -> "can't check"), v3 = fusion of face + motion + appearance
(no face -> motion + appearance; no face AND no person -> "can't check").

Groups reported:  all test videos | talking vs full body | seen vs UNSEEN generators | each dataset
Qualities:        original | WhatsApp (480p / 720p copy) | forwarded (encoded twice)
Metrics:          AUC, accuracy, precision, recall, specificity, F1, EER (cut-off 0.5) + the bot's answers
                  (REAL / UNSURE / FAKE / CAN'T CHECK) and correct / wrong / unsure

Outputs in My Drive/DeepGuard_v3/results/:
  REPORT_v3.md, test_per_video.csv, test_summary.csv, roc_v1_v2_v3.png

Usage:  python evaluate.py
"""
import csv
import json
import sys
from collections import defaultdict

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from config import CFG, ensure_dirs
from data_v3 import all_records
from fusion_v3 import build_rows, decide, early_exit, fuse, load_scores, verdict

MODELS = ("v1", "v2", "v3")


def load_thresholds():
    t = {}
    for m, f in (("v1", "face_model_v1_thresholds.json"), ("v2", "face_model_v2_thresholds.json")):
        p = CFG.CKPT / f
        t[m] = json.loads(p.read_text()) if p.exists() else {"fake": CFG.DEFAULT_THRESHOLDS[0], "real": CFG.DEFAULT_THRESHOLDS[1]}
    return t


def answer(row, model, fusion, thr):
    """(score or None, bot answer) of one model for one row."""
    if model == "v3":
        if row["face"] is None and not row["person"]:
            return None, "CANNOT"
        e = early_exit(fusion, row["face"])
        p = fuse(fusion, row["face"], row["motion"], row["appearance"])
        if e:
            return p, e
        return p, decide(fusion, row, p, fusion["thresholds"])[0]
    p = row["face"] if model == "v2" else row["face_v1"]
    return (None, "CANNOT") if p is None else (p, verdict(p, thr[model]))


def metrics(y, p, cut=0.5):
    y, p = np.asarray(y), np.asarray(p)
    if len(y) == 0:
        return {}
    pred = (p >= cut).astype(int)
    tp, tn = int(((pred == 1) & (y == 1)).sum()), int(((pred == 0) & (y == 0)).sum())
    fp, fn = int(((pred == 1) & (y == 0)).sum()), int(((pred == 0) & (y == 1)).sum())
    both = len(set(y.tolist())) > 1
    eer = None
    if both:
        fpr, tpr, _ = roc_curve(y, p)
        i = int(np.nanargmin(np.abs((1 - tpr) - fpr)))
        eer = float((fpr[i] + 1 - tpr[i]) / 2)
    prec = tp / (tp + fp) if tp + fp and (y == 1).any() else None
    rec = tp / (tp + fn) if tp + fn else None
    spec = tn / (tn + fp) if tn + fp else None
    return {"cut": cut, "auc": float(roc_auc_score(y, p)) if both else None, "accuracy": (tp + tn) / len(y),
            "balanced_accuracy": (rec + spec) / 2 if rec is not None and spec is not None else None,
            "precision": prec, "recall": rec, "specificity": spec,
            "f1": 2 * prec * rec / (prec + rec) if prec and rec else None, "eer": eer,
            "TN": tn, "FP": fp, "FN": fn, "TP": tp}


def group_summary(rows, model, name, quality, cut=0.5):
    """Metrics on the rows this model can score + its bot answers on ALL rows of the group.
    cut = cut-off for accuracy / F1 / confusion counts (v3: chosen on validation; v1, v2: 0.5). For v3 the 0.5 values
    are kept too (accuracy_at_0.5, balanced_accuracy_at_0.5) so both can be reported."""
    scored = [r for r in rows if r[f"{model}_p"] is not None]
    ys, ps = [r["label"] for r in scored], [r[f"{model}_p"] for r in scored]
    m = metrics(ys, ps, cut)
    if cut != 0.5 and scored:
        m0 = metrics(ys, ps, 0.5)
        m |= {"accuracy_at_0.5": m0["accuracy"], "balanced_accuracy_at_0.5": m0["balanced_accuracy"]}
    out = {"group": name, "quality": quality, "model": model, "videos": len(rows),
           "real": sum(r["label"] == 0 for r in rows), "fake": sum(r["label"] == 1 for r in rows),
           "scored": len(scored)} | {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}
    for lab, tag in ((0, "real"), (1, "fake")):
        a = [r[f"{model}_bot"] for r in rows if r["label"] == lab]
        for k in ("REAL", "UNSURE", "FAKE", "CANNOT"):
            out[f"bot_{tag}_{k}"] = round(a.count(k) / len(a), 4) if a else None
    right = sum((r[f"{model}_bot"] == "FAKE") == bool(r["label"]) and r[f"{model}_bot"] in ("REAL", "FAKE") for r in rows)
    wrong = sum(r[f"{model}_bot"] in ("REAL", "FAKE") for r in rows) - right
    n = len(rows) or 1
    out |= {"bot_correct": round(right / n, 4), "bot_wrong": round(wrong / n, 4),
            "bot_unsure_or_cannot": round(1 - (right + wrong) / n, 4)}
    return out


def groups(rows):
    yield "ALL test videos", rows
    for c, label in (("talking", "talking / upper body"), ("full_body", "full body (TT-DF)"),
                     ("everyday", "everyday actions (DeepAction)")):
        sub = [r for r in rows if r["category"] == c]
        if sub:
            yield label, sub
    unseen = [r for r in rows if r["holdout"] or r["dataset"] == "df26_unseen"]
    if unseen:
        ids = {id(r) for r in unseen}
        yield "fakes from UNSEEN generators (+ all test reals)", unseen + [r for r in rows if r["label"] == 0 and id(r) not in ids]
    for ds in sorted({r["dataset"] for r in rows}):
        yield f"dataset: {ds}", [r for r in rows if r["dataset"] == ds]


def roc_png(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"v1": ("#f47230", (0, (5, 2))), "v2": ("#6a4ce2", (0, (2, 2))), "v3": ("#257de0", "-")}
    panels = [("All test videos", lambda r: True), ("Full body (TT-DF)", lambda r: r["category"] == "full_body"),
              ("Unseen generators", lambda r: r["holdout"] or r["dataset"] == "df26_unseen" or r["label"] == 0)]
    panels = [(t, f) for t, f in panels if len({r["label"] for r in rows if f(r)}) > 1]
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 5), dpi=180, squeeze=False)
    for ax, (title, f) in zip(axes[0], panels):
        ax.plot([0, 1], [0, 1], color="#b3b3b3", lw=1, ls=(0, (3, 3)))
        for m in MODELS:
            sub = [r for r in rows if f(r) and r[f"{m}_p"] is not None]
            y = [r["label"] for r in sub]
            if len(set(y)) < 2:
                continue
            fpr, tpr, _ = roc_curve(y, [r[f"{m}_p"] for r in sub])
            c, ls = col[m]
            ax.plot(fpr, tpr, color=c, ls=ls, lw=2, label=f"{m}  AUC {roc_auc_score(y, [r[f'{m}_p'] for r in sub]):.3f} (n={len(sub)})")
        ax.set(title=title, xlabel="False positive rate (real called fake)", ylabel="True positive rate (fakes caught)",
               xlim=(0, 1), ylim=(0, 1.01))
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right", frameon=False, fontsize=8)
    fig.suptitle("DeepGuard ROC at WhatsApp quality: v1 vs v2 vs v3 (test videos; v1/v2 only score videos with a face)",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, facecolor="white")


def fmt(x, pct=False):
    if x is None or x == "":
        return "–"
    return f"{x:.0%}" if pct else f"{x:.3f}"


def main():
    ensure_dirs()
    fp = CFG.CKPT / "fusion.json"
    if not fp.exists():
        sys.exit("models/fusion.json missing - run step 6 first")
    fusion, thr = json.loads(fp.read_text()), load_thresholds()
    scores = load_scores(CFG.RESULTS)
    rows = build_rows(all_records(("test",)), scores, ("test",))
    if not rows:
        sys.exit("no test rows - check steps 4-5")
    for r in rows:
        for m in MODELS:
            r[f"{m}_p"], r[f"{m}_bot"] = answer(r, m, fusion, thr)
    summary = []
    for q in ("whatsapp", "forwarded", "original"):
        qrows = [r for r in rows if r["quality"] == q]
        for name, sub in groups(qrows):
            for m in MODELS:
                summary.append(group_summary(sub, m, name, q, cut_for(m, fusion)))
    R = CFG.RESULTS
    with open(R / "test_per_video.csv", "w", newline="", encoding="utf-8-sig") as fh:
        keys = ["dataset", "video_id", "label", "category", "holdout", "generator", "quality", "version", "person",
                "face", "motion", "appearance"] + [f"{m}_{k}" for m in MODELS for k in ("p", "bot")]
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    with open(R / "test_summary.csv", "w", newline="", encoding="utf-8-sig") as fh:
        fields = list(dict.fromkeys(k for s_ in summary for k in s_))
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(summary)
    roc_png([r for r in rows if r["quality"] == "whatsapp"], R / "roc_v1_v2_v3.png")
    write_report(summary, fusion, thr)
    print(f"\nsaved: {R / 'REPORT_v3.md'}, test_summary.csv, test_per_video.csv, roc_v1_v2_v3.png")


def cut_for(model, fusion):
    """v3: the single cut-off step 6 chose on validation (Youden's J); v1 / v2: 0.5."""
    if model == "v3" and (fusion.get("binary_threshold") or {}).get("youden") is not None:
        return float(fusion["binary_threshold"]["youden"])
    return 0.5


def write_report(summary, fusion, thr):
    L = ["# DeepGuard v3 — test results (people never trained on)", "",
         f"Bot thresholds — v3: FAKE ≥ {fusion['thresholds']['fake']}, REAL ≤ {fusion['thresholds']['real']} "
         f"(fused score; set on validation videos) · v2: FAKE ≥ {thr['v2']['fake']}, REAL ≤ {thr['v2']['real']} · "
         f"v1: FAKE ≥ {thr['v1']['fake']}, REAL ≤ {thr['v1']['real']}.", ""]
    if fusion.get("early_exit"):
        e = fusion["early_exit"]
        L += [f"v3 early exit (face score alone): FAKE ≥ {e['fake'] if e['fake'] is not None else 'off'}, "
              f"REAL ≤ {e['real'] if e['real'] is not None else 'off'}.", ""]
    if fusion.get("override"):
        L += ["v3 confident-check override: one check alone answers FAKE at ("
              + ", ".join(f"{b} ≥ {t}" for b, t in fusion["override"].items()) + "), cut-offs where ≥ 95 % of "
              "validation videos above were fake.", ""]
    b = fusion.get("binary_threshold") or {}
    if b.get("youden") is not None:
        L += [f"Plain FAKE/REAL metrics (accuracy, precision, recall, specificity, F1, balanced accuracy): v3 uses the "
              f"cut-off chosen on validation by Youden's J, P(fake) ≥ {b['youden']} (validation balanced accuracy "
              f"{b['val_balanced_accuracy']:.1%}); v1 and v2 use 0.5. AUC and EER do not depend on any cut-off.", ""]
    if fusion.get("veto"):
        L += ["v3 safety rule: a REAL answer becomes UNSURE when one check alone is very sure it is fake ("
              + ", ".join(f"{b} ≥ {t}" for b, t in fusion["veto"].items()) + ").", ""]
    for q, title in (("whatsapp", "WhatsApp quality (what the bot receives)"), ("forwarded", "Forwarded (encoded twice)"),
                     ("original", "Original quality")):
        rows = [s for s in summary if s["quality"] == q]
        if not rows:
            continue
        L += [f"## {title}", "", "| Group | Model | Videos | Scored | AUC | Cut-off | Accuracy | Balanced acc | Precision | Recall | "
              "Specificity | F1 | EER | Bot correct | Bot wrong | Unsure / can't check |", "|" + "---|" * 16]
        for s in rows:
            L.append(f"| {s['group']} | {s['model']} | {s['videos']} | {s['scored']} | {fmt(s.get('auc'))} | "
                     f"{fmt(s.get('cut'))} | {fmt(s.get('accuracy'))} | {fmt(s.get('balanced_accuracy'))} | "
                     f"{fmt(s.get('precision'))} | {fmt(s.get('recall'))} | {fmt(s.get('specificity'))} | {fmt(s.get('f1'))} | "
                     f"{fmt(s.get('eer'))} | {fmt(s['bot_correct'], True)} | {fmt(s['bot_wrong'], True)} | "
                     f"{fmt(s['bot_unsure_or_cannot'], True)} |")
        L.append("")
    L += ["## How the bot answers (WhatsApp quality, all test videos)", "",
          "| Model | Real videos: REAL / UNSURE / FAKE / can't check | Fake videos: FAKE / UNSURE / REAL / can't check |", "|---|---|---|"]
    for s in summary:
        if s["quality"] == "whatsapp" and s["group"] == "ALL test videos":
            L.append(f"| {s['model']} | " + " / ".join(fmt(s[f'bot_real_{k}'], True) for k in ("REAL", "UNSURE", "FAKE", "CANNOT"))
                     + " | " + " / ".join(fmt(s[f'bot_fake_{k}'], True) for k in ("FAKE", "UNSURE", "REAL", "CANNOT")) + " |")
    L += ["", "Notes: accuracy / F1 / balanced accuracy use the Cut-off column (v3: chosen on validation; v1, v2: 0.5) on "
          "the videos each model can score; v3's values at 0.5 are in test_summary.csv (accuracy_at_0.5). The bot columns use each model's own "
          "thresholds on ALL videos (v1/v2 cannot check videos without a visible face). Splits are by person; held-out "
          "generators are never trained on.", ""]
    (CFG.RESULTS / "REPORT_v3.md").write_text("\n".join(L))
    print("\n".join(L[:40]))


if __name__ == "__main__":
    main()
