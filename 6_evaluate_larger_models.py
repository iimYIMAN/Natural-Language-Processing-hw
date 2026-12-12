"""
Score a larger-model results file with the exact HW3 metrics, and
compare it paired-by-item against the 3B HW3 file.

Usage:
  python3 6_evaluate_larger_models.py experiment_results_qwen7b.json
  python3 6_evaluate_larger_models.py experiment_results_llama8b.json \
      --baseline experiment_results_hw3.json

Metrics are copied from 3_evaluate_hw3.py (FCR, LVR, substring
soft-match Acc, chrF n=1..6 beta=2; bootstrap n=1000, seed=42) so the
numbers are directly comparable with the 3B table. Only conditions
present in the larger-model file are scored.
"""

import argparse
import json
import re
from collections import Counter

import numpy as np

ALL_CONDITIONS = ["en_direct", "ko_direct", "th_direct", "en_pivot",
                  "ko_control_step", "ko_native_2step",
                  "en_direct_3shot", "ko_direct_3shot"]


def chrf(pred, ref, n=6, beta=2):
    def ngrams(s, k):
        return Counter(s[i:i + k] for i in range(len(s) - k + 1)) \
            if len(s) >= k else Counter()
    precs, recs = [], []
    for k in range(1, n + 1):
        p, r = ngrams(pred, k), ngrams(ref, k)
        overlap = sum((p & r).values())
        precs.append(overlap / max(sum(p.values()), 1))
        recs.append(overlap / max(sum(r.values()), 1))
    p, r = sum(precs) / n, sum(recs) / n
    return (1 + beta * beta) * p * r / (beta * beta * p + r) \
        if p + r > 0 else 0.0


def parse_and_eval(raw_str, gt):
    cleaned = re.sub(r"```json|```", "", str(raw_str)).strip()
    try:
        obj = json.loads(cleaned)
        if not isinstance(obj, dict) or "subject" not in obj \
                or "object" not in obj:
            return 0, 1, 0.0, 0.0
    except Exception:
        return 0, 1, 0.0, 0.0
    vals = f"{obj['subject']} {obj['object']}".strip()
    has_thai = bool(re.search(r"[\u0E00-\u0E7F]", vals))
    has_leakage = bool(re.search(r"[\uAC00-\uD7A3a-zA-Z]", vals))
    lang_violation = 1 if (not has_thai or has_leakage) else 0
    score, chrf_scores = 0.0, []
    for k in ["subject", "object"]:
        pred_v, gt_v = str(obj[k]).strip(), str(gt[k]).strip()
        if pred_v and gt_v and (pred_v == gt_v or pred_v in gt_v
                                or gt_v in pred_v):
            score += 0.5
        chrf_scores.append(chrf(pred_v, gt_v))
    return 1, lang_violation, score, float(np.mean(chrf_scores))


def metrics_by_condition(rows):
    out = {}
    for cond in ALL_CONDITIONS:
        vals = [parse_and_eval(r[cond], r["gt_th"])
                for r in rows if cond in r]
        if vals:
            out[cond] = {"fcr": [v[0] for v in vals],
                         "lvr": [v[1] for v in vals],
                         "acc": [v[2] for v in vals],
                         "chrf": [v[3] for v in vals]}
    return out


def bootstrap_ci(a, b, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    diffs = np.array(a) - np.array(b)
    boot = [np.mean(rng.choice(diffs, size=len(diffs), replace=True))
            for _ in range(n_boot)]
    return (np.mean(diffs) * 100, np.percentile(boot, 2.5) * 100,
            np.percentile(boot, 97.5) * 100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", help="larger-model results JSON")
    ap.add_argument("--baseline", default="experiment_results_hw3.json",
                    help="3B results JSON for paired comparison")
    args = ap.parse_args()

    with open(args.results, encoding="utf-8") as f:
        rows = json.load(f)
    metrics = metrics_by_condition(rows)
    print(f"=== {args.results} (n={len(rows)}) ===")
    for cond, m in metrics.items():
        print(f"{cond:<16} | FCR: {np.mean(m['fcr']) * 100:5.1f}% | "
              f"LVR: {np.mean(m['lvr']) * 100:5.1f}% | "
              f"Acc: {np.mean(m['acc']) * 100:5.1f}% | "
              f"chrF: {np.mean(m['chrf']) * 100:5.1f}")

    try:
        with open(args.baseline, encoding="utf-8") as f:
            base_rows = {r["id"]: r for r in json.load(f)}
    except FileNotFoundError:
        print(f"\n(baseline {args.baseline} not found; "
              "skipping paired comparison)")
        return

    print(f"\n=== Paired vs 3B baseline ({args.baseline}) ===")
    for cond, m in metrics.items():
        paired = [(parse_and_eval(r[cond], r["gt_th"]),
                   parse_and_eval(base_rows[r["id"]][cond],
                                  base_rows[r["id"]]["gt_th"]))
                  for r in rows
                  if cond in r and r["id"] in base_rows
                  and cond in base_rows[r["id"]]]
        if not paired:
            continue
        for idx, name in [(2, "Acc"), (1, "LVR")]:
            a = [p[0][idx] for p in paired]
            b = [p[1][idx] for p in paired]
            mean_d, lo, hi = bootstrap_ci(a, b)
            print(f"{cond:<16} {name} diff vs 3B: {mean_d:+6.2f}% | "
                  f"95% CI: [{lo:+6.2f}%, {hi:+6.2f}%] (n={len(paired)})")


if __name__ == "__main__":
    main()
