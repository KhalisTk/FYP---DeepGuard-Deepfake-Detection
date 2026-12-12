"""
fusion_v3.py — turning the three branch scores into one P(fake) and a REAL / UNSURE / FAKE answer
===================================================================================================
Shared by step 6 (fit + thresholds), step 7 (evaluation) and the bot (infer.py) - same maths everywhere.

  with a face   P = sigmoid(w1*logit(face) + w2*logit(motion) + w3*logit(appearance) + b)
  no face       P = sigmoid(w2'*logit(motion) + w3'*logit(appearance) + b')
  early exit    when the face branch alone is far beyond its own cut-offs, answer at once (fast)
  verdict       FAKE if P >= fake, REAL if P <= real, else UNSURE; no face AND no person -> CANNOT_ASSESS
"""
import json
import math

import numpy as np

QUALITIES = {"original": ("orig",), "whatsapp": ("wa_sd", "wa_hd"), "forwarded": ("wa_fwd",)}


def logit(p, eps=1e-4):
    p = min(max(float(p), eps), 1 - eps)
    return math.log(p / (1 - p))


def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z))


def fuse(fusion: dict, face=None, motion=None, appearance=None):
    """P(fake) from the available branch scores (None = branch unavailable)."""
    if face is not None and "with_face" in fusion:
        m = fusion["with_face"]
        z = m["intercept"] + m["coef"][0] * logit(face) + m["coef"][1] * logit(motion) + m["coef"][2] * logit(appearance)
    else:
        m = fusion["no_face"]
        z = m["intercept"] + m["coef"][0] * logit(motion) + m["coef"][1] * logit(appearance)
    return sigmoid(z)


def verdict(p, thr):
    return "FAKE" if p >= thr["fake"] else "REAL" if p <= thr["real"] else "UNSURE"


VETO_BRANCHES = ("appearance", "motion", "face")


def binary_thresholds(p_real, p_fake):
    """ONE cut-off for the plain FAKE/REAL metrics, chosen on VALIDATION (never test):
      youden    - maximises Youden's J = TPR - FPR, which is the same as maximising balanced accuracy
      eer_point - where false alarms = misses (the equal error rate)
    The bot itself keeps its two thresholds + UNSURE; these only replace the default 0.5 when reporting accuracy."""
    from sklearn.metrics import roc_curve
    y = np.r_[np.zeros(len(p_real)), np.ones(len(p_fake))]
    s = np.r_[np.asarray(p_real, float), np.asarray(p_fake, float)]
    fpr, tpr, th = roc_curve(y, s)
    th = np.clip(th, 0.0, 1.0)
    i = int(np.argmax(tpr - fpr))
    k = int(np.argmin(np.abs(fpr - (1 - tpr))))
    return {"youden": round(float(th[i]), 4), "youden_J": round(float(tpr[i] - fpr[i]), 4),
            "val_balanced_accuracy": round(float((tpr[i] + 1 - fpr[i]) / 2), 4),
            "val_fake_caught": round(float(tpr[i]), 4), "val_real_called_fake": round(float(fpr[i]), 4),
            "eer_point": round(float(th[k]), 4), "val_eer": round(float((fpr[k] + 1 - tpr[k]) / 2), 4)}


def apply_veto(fusion: dict, branches: dict, answer: str):
    """SAFETY RULE: a REAL answer becomes UNSURE when any single check scored at or above its veto cut-off.
    Returns (answer, name of the check that triggered it or None). FAKE and UNSURE answers are never changed."""
    v = fusion.get("veto") or {}
    if answer != "REAL" or not v:
        return answer, None
    for b in VETO_BRANCHES:
        s = branches.get(b)
        if b in v and s is not None and s >= v[b]:
            return "UNSURE", b
    return answer, None


def veto_thresholds(rows, thr, real_share=0.05, floor=0.8, min_fake_share=0.0, checks=VETO_BRANCHES):
    """Per-check veto cut-offs from validation rows (with r['fused']): the score that only `real_share` of real
    videos reach (at least `floor`). Kept only if the REAL answers it would overturn are mostly fakes
    (class-balanced), or too few (< 5) to judge. Returns ({check: cut-off}, {check: stats})."""
    n_real = max(1, sum(r["label"] == 0 for r in rows))
    n_fake = max(1, sum(r["label"] == 1 for r in rows))
    out, info = {}, {}
    for b in checks:
        reals = [r[b] for r in rows if r["label"] == 0 and r.get(b) is not None]
        if len(reals) < 20:
            continue
        t = float(max(floor, np.quantile(reals, 1 - real_share)))
        hit = [r for r in rows if r.get(b) is not None and r[b] >= t and verdict(r["fused"], thr) == "REAL"]
        nf, nr = sum(r["label"] == 1 for r in hit), sum(r["label"] == 0 for r in hit)
        share = (nf / n_fake) / max(nf / n_fake + nr / n_real, 1e-12) if hit else None
        keep = min_fake_share <= 0 or len(hit) < 5 or share >= min_fake_share
        info[b] = {"cut_off": round(t, 4), "overturned_fakes": nf, "overturned_reals": nr,
                   "balanced_fake_share": None if share is None else round(share, 3), "used": bool(keep)}
        if keep:
            out[b] = round(t, 4)
    return out, info


def apply_override(fusion: dict, branches: dict, answer: str):
    """CONFIDENT-CHECK OVERRIDE: the answer becomes FAKE when any single check scored at or above its override cut-off
    (a cut-off step 6 only sets where >= 95 % of validation videos above it were fake). Returns (answer, check or None)."""
    o = fusion.get("override") or {}
    if answer == "FAKE" or not o:
        return answer, None
    for b in VETO_BRANCHES:
        s = branches.get(b)
        if b in o and s is not None and s >= o[b]:
            return "FAKE", b
    return answer, None


def decide(fusion: dict, branches: dict, p: float, thr: dict):
    """The bot's answer from the fused score p: thresholds -> override (can make FAKE) -> safety rule (REAL -> UNSURE).
    Returns (answer, override_check or None, safety_check or None)."""
    answer, by_override = apply_override(fusion, branches, verdict(p, thr))
    answer, by_safety = apply_veto(fusion, branches, answer)
    return answer, by_override, by_safety


def override_thresholds(rows, checks=VETO_BRANCHES, min_precision=0.95, min_count=20, floor=0.5):
    """Per check, the LOWEST cut-off (>= floor) above which >= min_precision of validation videos are fake - counted as
    is AND with real and fake videos weighted equally - over at least min_count videos. None where none exists.
    Returns ({check: cut-off} for checks that qualify, {check: stats})."""
    out, info = {}, {}
    for b in checks:
        fr = np.array([r[b] for r in rows if r["label"] == 0 and r.get(b) is not None], float)
        ff = np.array([r[b] for r in rows if r["label"] == 1 and r.get(b) is not None], float)
        if len(fr) < 10 or len(ff) < 10:
            info[b] = {"cut_off": None, "why": "too few validation videos"}
            continue
        wr, wf = 0.5 / len(fr), 0.5 / len(ff)
        found = None
        for t in sorted({x for x in np.concatenate([fr, ff]) if x >= floor}):
            nr, nf = int((fr >= t).sum()), int((ff >= t).sum())
            if nr + nf < min_count:
                break
            bal = nf * wf / max(nf * wf + nr * wr, 1e-12)
            raw = nf / max(nr + nf, 1)
            if min(bal, raw) >= min_precision:
                found = {"cut_off": round(float(t), 4), "fakes_above": nf, "reals_above": nr,
                         "share_of_fakes_caught": round(nf / len(ff), 3), "share_of_reals_hit": round(nr / len(fr), 3)}
                break
        if found:
            out[b] = found["cut_off"]
            info[b] = found
        else:
            best = None
            for t in sorted({x for x in np.concatenate([fr, ff]) if x >= floor}):
                nr, nf = int((fr >= t).sum()), int((ff >= t).sum())
                if nr + nf < min_count:
                    break
                bal = nf * wf / max(nf * wf + nr * wr, 1e-12)
                best = max(best or 0, min(bal, nf / max(nr + nf, 1)))
            info[b] = {"cut_off": None, "best_precision_reached": None if best is None else round(best, 3)}
    return out, info


def early_exit(fusion: dict, face):
    """'FAKE' / 'REAL' when the face score alone settles it, else None."""
    e = fusion.get("early_exit")
    if face is None or not e:
        return None
    if e.get("fake") is not None and face >= e["fake"]:
        return "FAKE"
    if e.get("real") is not None and face <= e["real"]:
        return "REAL"
    return None


# ------------------------------------------------------------------ rows from saved scores (steps 6 and 7)
def load_scores(results_dir):
    out = {}
    for name in ("face", "face_v1", "motion", "appearance"):
        p = results_dir / "scores" / f"{name}.json"
        out[name] = json.loads(p.read_text()) if p.exists() else {}
    return out


def build_rows(records, scores, splits):
    """One row per (video, quality) with all branch scores at that quality.
    records: feature-index records (dataset, video_id, label, split, category, holdout, generator, variants)."""
    rows = []
    for r in records:
        if r.get("split") not in splits:
            continue
        ds, vid = r["dataset"], r["video_id"]
        m_all = scores["motion"].get(ds, {}).get(vid, {})
        a_all = scores["appearance"].get(ds, {}).get(vid, {})
        f_all = scores["face"].get(ds, {}).get(vid, {})
        f1_all = scores["face_v1"].get(ds, {}).get(vid, {})
        for q, vers in QUALITIES.items():
            v = next((x for x in vers if x in m_all and x in a_all), None)
            if v is None:
                continue
            person = bool(r["variants"].get(v, {}).get("person", False))
            rows.append({"dataset": ds, "video_id": vid, "label": int(r["label"]), "split": r["split"],
                         "category": r.get("category", "talking"), "holdout": int(r.get("holdout") or 0),
                         "generator": r.get("generator", ""), "quality": q, "version": v,
                         "motion": m_all[v], "appearance": a_all[v], "face": f_all.get(v),
                         "face_v1": f1_all.get(v), "person": person})
    return rows


def row_weights(rows, balance_sets=True):
    """Sample weights: every dataset counts equally (if balance_sets), split 50/50 by label inside a dataset that
    has both, then real and fake rows rescaled to equal totals. Without balance_sets: plain class balance."""
    from collections import defaultdict
    y = np.array([r["label"] for r in rows])
    w = np.ones(len(rows))
    if balance_sets:
        cells, sets = defaultdict(list), defaultdict(set)
        for i, r in enumerate(rows):
            cells[(r["dataset"], r["label"])].append(i)
            sets[r["dataset"]].add(r["label"])
        for (ds, lab), ix in cells.items():
            w[ix] = 1.0 / len(sets[ds]) / len(ix)
    for lab in (0, 1):
        m = w[y == lab].sum()
        if m > 0:
            w[y == lab] *= 0.5 / m
    return w * len(rows)


def fit_fusion(rows, C=1.0, balance_sets=True):
    """Two logistic regressions on validation rows: with-face (3 scores) and no-face (2 scores)."""
    from sklearn.linear_model import LogisticRegression
    out = {}
    wf = [r for r in rows if r["face"] is not None]
    for name, sub, keys in (("with_face", wf, ("face", "motion", "appearance")),
                            ("no_face", rows, ("motion", "appearance"))):
        y = np.array([r["label"] for r in sub])
        if len(sub) < 20 or len(set(y.tolist())) < 2:
            continue
        X = np.array([[logit(r[k]) for k in keys] for r in sub])
        lr = LogisticRegression(C=C, max_iter=2000).fit(X, y, sample_weight=row_weights(sub, balance_sets))
        out[name] = {"coef": [round(float(c), 5) for c in lr.coef_[0]], "intercept": round(float(lr.intercept_[0]), 5),
                     "inputs": list(keys), "n": int(len(sub)), "n_real": int((y == 0).sum()), "n_fake": int((y == 1).sum()),
                     "balanced_by_dataset": bool(balance_sets)}
    return out


def calibrate(p_real, p_fake, target_fa, target_miss):
    fake_t = float(np.clip(np.quantile(p_real, 1 - target_fa), 0.5, 0.95))
    real_t = float(min(np.clip(np.quantile(p_fake, target_miss), 0.05, 0.5), fake_t))
    return {"fake": round(fake_t, 4), "real": round(real_t, 4)}


def early_thresholds(face_real, face_fake, fa, miss, thr, min_precision=0.95, min_count=20):
    """Face-only cut-offs for answering at once. A side is used only if it is TRUSTWORTHY on validation:
      FAKE side: at most `fa` of real videos above it AND >= min_precision of the videos above it are fake
      REAL side: at most `miss` of fakes below it AND >= min_precision of the videos below it are real
    Precision must hold both as counted on validation and class-balanced (real and fake videos weighted equally), so
    neither the many fakes nor the many reals in a set can flatter a side. A side that never reaches min_precision with at
    least min_count videos is switched off (None)."""
    fr, ff = np.asarray(face_real, float), np.asarray(face_fake, float)
    if len(fr) < 10 or len(ff) < 10:
        return None
    wr, wf = 0.5 / len(fr), 0.5 / len(ff)

    def search(cands, side):
        for t in cands:                                    # loosest cut-off first; stop at the first that is safe
            if side == "fake":
                nr, nf = (fr >= t).sum(), (ff >= t).sum()
                good, bad = nf * wf, nr * wr
            else:
                nr, nf = (fr <= t).sum(), (ff <= t).sum()
                good, bad = nr * wr, nf * wf
            raw = (nf if side == "fake" else nr) / max(nr + nf, 1)
            if nr + nf >= min_count and min(good / max(good + bad, 1e-12), raw) >= min_precision:
                return round(float(t), 4)
        return None

    ef0 = float(max(np.quantile(fr, 1 - fa), thr["fake"], 0.5))
    er0 = float(min(np.quantile(ff, miss), thr["real"], 0.5))
    fake_c = sorted({x for x in np.concatenate([fr, ff]) if x >= ef0} | {ef0})
    real_c = sorted({x for x in np.concatenate([fr, ff]) if x <= er0} | {er0}, reverse=True)
    out = {"fake": search(fake_c, "fake"), "real": search(real_c, "real")}
    return out if (out["fake"] is not None or out["real"] is not None) else None
