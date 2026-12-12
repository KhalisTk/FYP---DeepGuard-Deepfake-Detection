"""
STEP 6 — FUSION + THRESHOLDS: combine the 3 branch scores and set the bot's REAL / UNSURE / FAKE cut-offs
==========================================================================================================
Fitted ONLY on VALIDATION videos of the sets where every branch is genuinely out-of-sample
(config.FUSION_FIT_SETS: DF26 with v2's out-of-fold face scores, FF++, SynthForensics, TT-DF, real_check val half).
  1. fusion weights: logistic regression with face (3 scores) and without face (motion + appearance)
  2. thresholds on the fused score at WhatsApp quality: at most TARGET_FALSE_ALARM of validation REAL videos
     called FAKE, at most TARGET_MISS of validation FAKES called REAL (as v2's recalibration)
  3. early exit: face-only cut-offs so extreme that <= 2 % of real / <= 3 % of fake validation videos pass
     them -> the bot answers at once, without running the slower branches (only if >= 95 % right, else off)
  4. safety rule (VETO_*): a REAL answer becomes UNSURE when any one check is very sure the video is fake
  5. a table of other threshold targets on validation, to pick from (--false_alarm / --miss)
-> models/fusion.json (used by step 7 and the bot) + models/thresholds.json + results/fusion_validation.json
No test video is used here.

Usage:
    python fuse_calibrate.py
    python fuse_calibrate.py --false_alarm 0.20 --miss 0.25      # other targets
"""
import argparse
import json
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

from config import CFG, ensure_dirs
from data_v3 import all_records
from fusion_v3 import (binary_thresholds, build_rows, calibrate, decide, early_exit, early_thresholds, fit_fusion, fuse, load_scores,
                       override_thresholds, verdict, veto_thresholds)


def auc(rows, key):
    y = [r["label"] for r in rows if r.get(key) is not None]
    p = [r[key] for r in rows if r.get(key) is not None]
    return round(float(roc_auc_score(y, p)), 4) if len(set(y)) > 1 else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--false_alarm", type=float, default=CFG.TARGET_FALSE_ALARM)
    ap.add_argument("--miss", type=float, default=CFG.TARGET_MISS)
    ap.add_argument("--veto_checks", default=",".join(CFG.VETO_CHECKS) if CFG.VETO_ENABLED else "none",
                    help="checks that may trigger the safety rule: e.g. appearance  |  appearance,motion  |  all  |  none")
    ap.add_argument("--override", default=",".join(CFG.OVERRIDE_CHECKS) or "none",
                    help="checks that may answer FAKE on their own when >= 95 %% sure on validation: "
                         "e.g. appearance  |  appearance,motion  |  all  |  none")
    ap.add_argument("--veto_share", type=float, default=CFG.VETO_REAL_SHARE,
                    help="share of validation REAL videos allowed above each check's cut-off (smaller = stricter rule)")
    args = ap.parse_args()
    from fusion_v3 import VETO_BRANCHES
    vc = args.veto_checks.strip().lower()
    checks = () if vc in ("none", "off", "") else VETO_BRANCHES if vc == "all" else tuple(
        c.strip() for c in vc.split(",") if c.strip() in VETO_BRANCHES)
    oc = args.override.strip().lower()
    ochecks = () if oc in ("none", "off", "") else VETO_BRANCHES if oc == "all" else tuple(
        c.strip() for c in oc.split(",") if c.strip() in VETO_BRANCHES)
    ensure_dirs()
    scores = load_scores(CFG.RESULTS)
    if not scores["motion"] or not scores["appearance"]:
        sys.exit("no motion / appearance scores - run step 5 first")
    recs = all_records(("val",), CFG.FUSION_FIT_SETS)
    rows = build_rows(recs, scores, ("val",))
    if not rows:
        sys.exit("no validation rows with all scores - check steps 4-5")
    fusion = fit_fusion(rows, balance_sets=CFG.FUSION_BALANCE_SETS)
    if "no_face" not in fusion:
        sys.exit("not enough validation videos (with both labels) to fit the fusion")
    for r in rows:
        r["fused"] = fuse(fusion, r["face"], r["motion"], r["appearance"])
    wa = [r for r in rows if r["quality"] in ("whatsapp", "forwarded")] or rows
    p_real = [r["fused"] for r in wa if r["label"] == 0]
    p_fake = [r["fused"] for r in wa if r["label"] == 1]
    if min(len(p_real), len(p_fake)) < CFG.CALIB_MIN_PER_CLASS:
        sys.exit(f"only {len(p_real)} real / {len(p_fake)} fake validation videos - need {CFG.CALIB_MIN_PER_CLASS} each")
    thr = calibrate(p_real, p_fake, args.false_alarm, args.miss)
    fr = [r["face"] for r in wa if r["label"] == 0 and r["face"] is not None]
    ff = [r["face"] for r in wa if r["label"] == 1 and r["face"] is not None]
    fusion["early_exit"] = early_thresholds(fr, ff, CFG.EARLY_FAKE_FALSE_ALARM, CFG.EARLY_REAL_MISS, thr,
                                            CFG.EARLY_MIN_PRECISION, CFG.EARLY_MIN_COUNT)
    fusion["thresholds"] = thr
    fusion["targets"] = {"false_alarm": args.false_alarm, "miss": args.miss}
    fusion["binary_threshold"] = binary_thresholds(p_real, p_fake)
    veto_info = {}
    fusion["veto"] = {}
    if checks:
        fusion["veto"], veto_info = veto_thresholds(wa, thr, args.veto_share, CFG.VETO_FLOOR, CFG.VETO_MIN_FAKE_SHARE,
                                                    checks)
    fusion["veto_settings"] = {"checks": list(checks), "real_share": args.veto_share}
    fusion["override"], override_info = {}, {}
    if ochecks:
        fusion["override"], override_info = override_thresholds(wa, ochecks, CFG.OVERRIDE_MIN_PRECISION,
                                                                CFG.OVERRIDE_MIN_COUNT)
    fusion["fit_sets"] = list(CFG.FUSION_FIT_SETS)

    # how it does on the validation videos (honest only for the shape; real results come from step 7 on test)
    def bot(r, t=thr, fz=fusion):
        return decide(fz, r, r["fused"], t)[0]

    def rates(sub, lab, t=thr, fz=fusion):
        v = [bot(r, t, fz) for r in sub if r["label"] == lab]
        return {k: round(v.count(k) / len(v), 3) for k in ("REAL", "UNSURE", "FAKE")} if v else None
    exits = [early_exit(fusion, r["face"]) for r in wa]
    n_exit = sum(e is not None for e in exits)
    ok_exit = sum(e is not None and (e == "FAKE") == bool(r["label"]) for e, r in zip(exits, wa))
    summary = {"n_rows": len(rows), "per_branch_auc_whatsapp": {k: auc(wa, k) for k in ("face", "motion", "appearance", "fused")},
               "per_set_auc_whatsapp": {ds: {k: auc([r for r in wa if r["dataset"] == ds], k)
                                             for k in ("face", "motion", "appearance", "fused")}
                                        for ds in sorted({r["dataset"] for r in wa})},
               "bot_on_validation": {"real_videos": rates(wa, 0), "fake_videos": rates(wa, 1)},
               "bot_on_validation_without_safety_rule": {"real_videos": rates(wa, 0, thr, {"override": fusion["override"]}),
                                                         "fake_videos": rates(wa, 1, thr, {"override": fusion["override"]})},
               "bot_on_validation_without_rules": {"real_videos": rates(wa, 0, thr, {}),
                                                   "fake_videos": rates(wa, 1, thr, {})},
               "override": override_info,
               "safety_rule": veto_info,
               "early_exit": {"share": round(n_exit / len(wa), 3), "correct": round(ok_exit / max(1, n_exit), 3)}}
    (CFG.CKPT / "fusion.json").write_text(json.dumps(fusion, indent=1))
    (CFG.CKPT / "thresholds.json").write_text(json.dumps(thr | {"targets": fusion["targets"]}, indent=1))
    (CFG.RESULTS / "fusion_validation.json").write_text(json.dumps(summary, indent=1))

    print("=" * 90 + "\nFUSION (fitted on validation videos only)\n" + "=" * 90)
    for k in ("with_face", "no_face"):
        if k in fusion:
            m = fusion[k]
            print(f"  {k:<10} weights {dict(zip(m['inputs'], m['coef']))}, bias {m['intercept']} "
                  f"({m['n_real']} real / {m['n_fake']} fake rows)")
    print(f"\nvalidation AUC at WhatsApp quality: {summary['per_branch_auc_whatsapp']}")
    for ds, a in summary["per_set_auc_whatsapp"].items():
        print(f"  {ds:<16} {a}")
    print(f"\nbot thresholds: FAKE if P >= {thr['fake']}, REAL if P <= {thr['real']}, else UNSURE "
          f"(targets: false alarms {args.false_alarm:.0%}, misses {args.miss:.0%})")
    print(f"  validation real videos -> {summary['bot_on_validation']['real_videos']}")
    print(f"  validation fake videos -> {summary['bot_on_validation']['fake_videos']}")
    if fusion["early_exit"]:
        e = fusion["early_exit"]
        print(f"early exit (face score alone): FAKE >= {e['fake'] if e['fake'] is not None else 'off'}, REAL <= "
              f"{e['real'] if e['real'] is not None else 'off'} -> {summary['early_exit']['share']:.0%} of validation "
              f"videos answered at once, {summary['early_exit']['correct']:.0%} of those correctly")
    else:
        print(f"early exit: OFF (the face score alone was never right >= {CFG.EARLY_MIN_PRECISION:.0%} of the time "
              f"on validation) - every video gets the full check")
    if checks:
        nv = summary["bot_on_validation_without_safety_rule"]
        print(f"\nsafety rule (REAL -> UNSURE when one check is very sure it is fake): {fusion['veto'] or 'no check qualified'}")
        for b, i in veto_info.items():
            print(f"  {b:<11} cut-off {i['cut_off']}: would overturn {i['overturned_fakes']} fake + {i['overturned_reals']} "
                  f"real REAL answers -> {'USED' if i['used'] else 'not used (overturns too many real videos)'}")
        print(f"  fakes called REAL: {nv['fake_videos']['REAL']:.1%} without the rule -> "
              f"{summary['bot_on_validation']['fake_videos']['REAL']:.1%} with it; real videos answered REAL: "
              f"{nv['real_videos']['REAL']:.1%} -> {summary['bot_on_validation']['real_videos']['REAL']:.1%}")

    if ochecks:
        print(f"\nconfident-check override (one check alone -> FAKE, only where >= {CFG.OVERRIDE_MIN_PRECISION:.0%} of "
              f"validation videos above its cut-off were fake, >= {CFG.OVERRIDE_MIN_COUNT} videos):")
        for b, i in override_info.items():
            if i.get("cut_off") is not None:
                print(f"  {b:<11} cut-off {i['cut_off']}: {i['fakes_above']} fake + {i['reals_above']} real validation "
                      f"videos above it ({i['share_of_fakes_caught']:.1%} of fakes, {i['share_of_reals_hit']:.1%} of reals)")
            else:
                why = i.get("why") or (f"never >= {CFG.OVERRIDE_MIN_PRECISION:.0%} right (best "
                                       f"{i.get('best_precision_reached')})")
                print(f"  {b:<11} OFF - {why}")
        nr_ = summary["bot_on_validation_without_rules"]
        print(f"  effect with all rules: fakes answered FAKE {nr_['fake_videos']['FAKE']:.1%} -> "
              f"{summary['bot_on_validation']['fake_videos']['FAKE']:.1%}; real videos answered FAKE "
              f"{nr_['real_videos']['FAKE']:.1%} -> {summary['bot_on_validation']['real_videos']['FAKE']:.1%}")

    # other threshold targets, to choose from (validation, WhatsApp quality, with the safety rule)
    print(f"\nthreshold options on VALIDATION with safety rule = {', '.join(checks) or 'off'}, override = "
          f"{', '.join(fusion['override']) or 'off'} "
          f"(pick with --false_alarm X --miss Y, then rerun steps 6 + 7):")
    print(f"  {'false alarm':>11} {'miss':>5} {'FAKE >=':>8} {'REAL <=':>8} | real videos: REAL/UNSURE/FAKE | "
          f"fake videos: REAL/UNSURE/FAKE | wrong  unsure")
    for fa_t in (0.20, 0.15, 0.12, 0.10):
        for mi_t in (0.25, 0.20, 0.15, 0.10):
            t = calibrate(p_real, p_fake, fa_t, mi_t)
            fz = dict(fusion)
            fz["veto"] = veto_thresholds(wa, t, args.veto_share, CFG.VETO_FLOOR, CFG.VETO_MIN_FAKE_SHARE,
                                         checks)[0] if checks else {}
            fz["override"] = fusion["override"]
            rr, rf = rates(wa, 0, t, fz), rates(wa, 1, t, fz)
            wrong = (rr["FAKE"] + rf["REAL"]) / 2
            uns = (rr["UNSURE"] + rf["UNSURE"]) / 2
            mark = "  <- current" if (fa_t, mi_t) == (args.false_alarm, args.miss) else ""
            print(f"  {fa_t:>11.0%} {mi_t:>5.0%} {t['fake']:>8.3f} {t['real']:>8.3f} | "
                  f"{rr['REAL']:>8.0%} {rr['UNSURE']:>6.0%} {rr['FAKE']:>5.0%}       | "
                  f"{rf['REAL']:>8.0%} {rf['UNSURE']:>6.0%} {rf['FAKE']:>5.0%}       | {wrong:>5.0%} {uns:>6.0%}{mark}")
    print("  (wrong / unsure = average of real and fake videos; validation only - the real check is step 7 on test)")
    b = fusion["binary_threshold"]
    print(f"\nsingle cut-off for the plain FAKE/REAL metrics (chosen on validation, replaces the default 0.5 in step 7):"
          f"\n  Youden's J (= best balanced accuracy): P(fake) >= {b['youden']}  -> on validation: fakes caught "
          f"{b['val_fake_caught']:.1%}, reals called fake {b['val_real_called_fake']:.1%}, balanced accuracy "
          f"{b['val_balanced_accuracy']:.1%}\n  equal-error point: {b['eer_point']} (validation EER {b['val_eer']:.1%})"
          f"\n  (the bot keeps its two thresholds + UNSURE; this cut-off is only for reporting accuracy / F1 / confusion matrix)")
    print(f"\nsaved {CFG.CKPT / 'fusion.json'}\nnext: step 7 (evaluate on the TEST videos)")


if __name__ == "__main__":
    main()
