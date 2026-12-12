"""
HW3 evaluation — run on the Mac after 4_run_hw3_conditions.py finishes.

Reads experiment_results_hw3.json (falls back to experiment_results.json
for the five HW2 conditions) and prints:
  - Extended Table 1: FCR, LVR, Acc(All), Acc(Cond) and chrF for all
    8 conditions (5 HW2 + ko_native_2step, en_direct_3shot, ko_direct_3shot).
  - Bootstrap 95% CIs (n_boot=1000, seed=42) for the HW3 comparisons:
      ko_native_2step vs ko_direct, vs en_pivot, vs ko_control_step
      en_direct_3shot vs en_direct, ko_direct_3shot vs ko_direct
  - The 3-shot metrics on the 97 non-exemplar items as well as on all
    100, so the few-shot numbers are not inflated by the 3 exemplars
    that appeared in the prompt.
  - A false-positive audit list (30 items, seed 42) where the substring
    soft-match gave credit but chrF is low or the output is much longer
    than the reference — the manual check HW2 Table 3, item 2 asks for.
    Saved to false_positive_audit.json.

chrF here is a pure-Python character n-gram F-score (n = 1..6,
beta = 2, the standard chrF setting). It needs no extra package, so it
runs in the same environment as the HW2 evaluation. It is computed per
slot (subject / object) against the Thai reference and averaged.
"""

import json, re, random
from collections import Counter
import numpy as np

RESULTS_FILE = "experiment_results_hw3.json"
FALLBACK_FILE = "experiment_results.json"
AUDIT_FILE = "false_positive_audit.json"

OLD_CONDITIONS = ["en_direct", "ko_direct", "th_direct", "en_pivot", "ko_control_step"]
NEW_CONDITIONS = ["ko_native_2step", "en_direct_3shot", "ko_direct_3shot"]
ALL_CONDITIONS = OLD_CONDITIONS + NEW_CONDITIONS


def parse_and_eval(raw_str, gt):
    cleaned = re.sub(r"```json|```", "", raw_str).strip()
    try:
        obj = json.loads(cleaned)
        if not isinstance(obj, dict) or "subject" not in obj or "object" not in obj:
            return 0, 1, 0.0, 0.0
    except Exception:
        return 0, 1, 0.0, 0.0

    vals = f"{obj['subject']} {obj['object']}".strip()
    has_thai = bool(re.search(r"[\u0E00-\u0E7F]", vals))
    has_leakage = bool(re.search(r"[\uAC00-\uD7A3a-zA-Z]", vals))
    lang_violation = 1 if (not has_thai or has_leakage) else 0

    score = 0.0
    chrf_scores = []
    for k in ["subject", "object"]:
        pred_v, gt_v = str(obj[k]).strip(), str(gt[k]).strip()
        if pred_v and gt_v and (pred_v == gt_v or pred_v in gt_v or gt_v in pred_v):
            score += 0.5
        chrf_scores.append(chrf(pred_v, gt_v))
    return 1, lang_violation, score, float(np.mean(chrf_scores))


def chrf(pred, ref, n=6, beta=2):
    def ngrams(s, k):
        return Counter(s[i:i + k] for i in range(len(s) - k + 1)) if len(s) >= k else Counter()
    precs, recs = [], []
    for k in range(1, n + 1):
        p, r = ngrams(pred, k), ngrams(ref, k)
        overlap = sum((p & r).values())
        precs.append(overlap / max(sum(p.values()), 1))
        recs.append(overlap / max(sum(r.values()), 1))
    p, r = sum(precs) / n, sum(recs) / n
    return (1 + beta * beta) * p * r / (beta * beta * p + r) if p + r > 0 else 0.0


def bootstrap_ci(arr_a, arr_b, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    diffs = np.array(arr_a) - np.array(arr_b)
    boot_means = [np.mean(rng.choice(diffs, size=len(diffs), replace=True)) for _ in range(n_boot)]
    return np.mean(diffs) * 100, np.percentile(boot_means, 2.5) * 100, np.percentile(boot_means, 97.5) * 100


def main():
    try:
        with open(RESULTS_FILE, "r", encoding="utf-8") as f:
            results = json.load(f)
    except FileNotFoundError:
        with open(FALLBACK_FILE, "r", encoding="utf-8") as f:
            results = json.load(f)
        print(f"Note: {RESULTS_FILE} not found, using {FALLBACK_FILE} (HW2 conditions only).")

    # Exemplar ids are the first item of Person_Bio, Org_Info, Person_Role,
    # exactly as chosen by 4_run_hw3_conditions.py.
    exemplar_ids = []
    seen_domains = set()
    for row in results:
        if row["domain"] in ("Person_Bio", "Org_Info", "Person_Role") and row["domain"] not in seen_domains:
            exemplar_ids.append(row["id"])
            seen_domains.add(row["domain"])
    print(f"Exemplar ids (few-shot): {exemplar_ids}")

    def summarise(rows, label):
        print(f"\n=== {label} (n={len(rows)}) ===")
        metrics = {c: {"fcr": [], "lvr": [], "acc": [], "chrf": []} for c in ALL_CONDITIONS}
        for row in rows:
            for c in ALL_CONDITIONS:
                if c not in row:
                    continue
                fcr, lvr, acc, cf = parse_and_eval(row[c], row["gt_th"])
                metrics[c]["fcr"].append(fcr)
                metrics[c]["lvr"].append(lvr)
                metrics[c]["acc"].append(acc)
                metrics[c]["chrf"].append(cf)
        for c in ALL_CONDITIONS:
            m = metrics[c]
            if not m["fcr"]:
                print(f"{c:<16} | (not run yet)")
                continue
            fcr_m = np.mean(m["fcr"]) * 100
            lvr_m = np.mean(m["lvr"]) * 100
            acc_all = np.mean(m["acc"]) * 100
            valid = [a for f, a in zip(m["fcr"], m["acc"]) if f == 1]
            acc_cond = (np.mean(valid) * 100) if valid else 0.0
            chrf_m = np.mean(m["chrf"]) * 100
            print(f"{c:<16} | FCR: {fcr_m:5.1f}% | LVR: {lvr_m:5.1f}% | "
                  f"Acc(All): {acc_all:5.1f}% | Acc(Cond): {acc_cond:5.1f}% | chrF: {chrf_m:5.1f}")
        return metrics

    metrics_all = summarise(results, "Table 1 (all items)")

    non_ex = [r for r in results if r["id"] not in exemplar_ids]
    metrics_97 = summarise(non_ex, "Table 1 — 3-shot conditions on 97 non-exemplar items")

    print("\n=== Table 2: HW3 paired differences & 95% Bootstrap CI (%) ===")
    tests = [
        ("ko_native_2step LVR - ko_direct LVR", metrics_all["ko_native_2step"]["lvr"], metrics_all["ko_direct"]["lvr"]),
        ("ko_native_2step Acc - ko_direct Acc", metrics_all["ko_native_2step"]["acc"], metrics_all["ko_direct"]["acc"]),
        ("ko_native_2step Acc - en_pivot Acc", metrics_all["ko_native_2step"]["acc"], metrics_all["en_pivot"]["acc"]),
        ("ko_native_2step Acc - ko_control_step Acc", metrics_all["ko_native_2step"]["acc"], metrics_all["ko_control_step"]["acc"]),
        ("en_direct_3shot Acc - en_direct Acc (97)", metrics_97["en_direct_3shot"]["acc"], metrics_97["en_direct"]["acc"]),
        ("ko_direct_3shot LVR - ko_direct LVR (97)", metrics_97["ko_direct_3shot"]["lvr"], metrics_97["ko_direct"]["lvr"]),
        ("ko_direct_3shot Acc - ko_direct Acc (97)", metrics_97["ko_direct_3shot"]["acc"], metrics_97["ko_direct"]["acc"]),
    ]
    for name, a, b in tests:
        if not a or not b or len(a) != len(b):
            print(f"{name:<45} | (skipped — missing data)")
            continue
        mean_d, low, high = bootstrap_ci(a, b, n_boot=1000, seed=42)
        print(f"{name:<45} | Diff: {mean_d:+6.2f}% | 95% CI: [{low:+6.2f}%, {high:+6.2f}%]")

    # --- False-positive audit: soft-match credit, but low chrF or long output.
    random.seed(42)
    audit = []
    for row in results:
        for c in ALL_CONDITIONS:
            if c not in row:
                continue
            fcr, lvr, acc, cf = parse_and_eval(row[c], row["gt_th"])
            if acc > 0 and (cf < 0.30 or len(str(row[c])) > 200):
                audit.append({
                    "id": row["id"], "condition": c,
                    "pred_raw": row[c], "gt_th": row["gt_th"],
                    "soft_match_acc": acc, "chrf": round(cf, 3),
                })
    random.shuffle(audit)
    audit = audit[:30]
    with open(AUDIT_FILE, "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)
    print(f"\nFalse-positive audit: {len(audit)} cases saved to {AUDIT_FILE}.")
    print("Manually check these 30: does the soft-match credit look right, or is it a false positive?")


if __name__ == "__main__":
    main()
