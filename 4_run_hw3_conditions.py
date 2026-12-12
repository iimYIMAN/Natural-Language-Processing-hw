"""
HW3 new conditions — run on the MacBook Air (Apple Silicon, MLX).

What this adds to HW2 (same 100 items, same model, same greedy decoding):
  1. ko_native_2step : two-step, Korean prompts for BOTH steps
       Step 1 (Korean prompt): extract KO -> Korean JSON
       Step 2 (Korean prompt): translate Korean JSON values -> Thai JSON
       This is the missing control in HW2 Table 3, item 3. In HW2 both
       two-step paths used English prompts in step 1/2, so instruction
       language and pivot language were confounded.
  2. en_direct_3shot : English direct prompt + 3 few-shot examples
  3. ko_direct_3shot : Korean direct prompt + the SAME 3 few-shot examples
       This tests whether few-shot Thai examples break the
       source-language lock-in (HW2 Table 3, item 2, second half).

Design decisions (so the results stay defensible):
  - Loads benchmark_100_clean.json (the already-cleaned ground truth).
    It does NOT re-translate / re-align the ground truth. The GT
    alignment step from 2_run_experiments.py is intentionally left out.
  - Loads the existing experiment_results.json and only ADDS the three
    new keys. The five HW2 conditions are never overwritten.
  - Writes to experiment_results_hw3.json (a new file). The original
    experiment_results.json stays untouched until you decide to merge.
  - Checkpoints every 10 items, and resumes from
    experiment_results_hw3.json if it already exists, so a freeze /
    restart does not lose the run.
  - Few-shot exemplars are the first item of Person_Bio, Org_Info and
    Person_Role in the benchmark (chosen by the script at run time, so
    no hard-coded Thai strings can go stale). Those 3 items are still
    run, but 3_evaluate_hw3.py reports the 3-shot metrics both on all
    100 items and on the 97 non-exemplar items, because the exemplars
    have seen their own answers in the prompt.

Run (in the same folder as benchmark_100_clean.json and
experiment_results.json, on the Mac):
    python3 4_run_hw3_conditions.py
Expected: 100 items x 4 model calls = 400 calls, roughly 15-25 minutes
on the MLX 4-bit model, similar to the HW2 run. Keep only Terminal +
one Jupyter/browser tab open, as in HW2.
"""

import json
import os
from mlx_lm import load, generate

BENCH_FILE = "benchmark_100_clean.json"
OLD_RESULTS_FILE = "experiment_results.json"
NEW_RESULTS_FILE = "experiment_results_hw3.json"


def main():
    model, tokenizer = load("mlx-community/Qwen2.5-3B-Instruct-4bit")

    def ask_llm(prompt, max_tokens=128):
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        return generate(
            model, tokenizer, prompt=text, max_tokens=max_tokens, verbose=False
        ).strip()

    with open(BENCH_FILE, "r", encoding="utf-8") as f:
        bench = json.load(f)
    with open(OLD_RESULTS_FILE, "r", encoding="utf-8") as f:
        old_results = json.load(f)

    # --- Few-shot exemplars: first item of three domains, chosen at run time.
    exemplar_ids = []
    for domain in ["Person_Bio", "Org_Info", "Person_Role"]:
        for item in bench:
            if item["domain"] == domain:
                exemplar_ids.append(item["id"])
                break
    by_id = {item["id"]: item for item in bench}
    exemplars = [by_id[i] for i in exemplar_ids]

    def few_shot_block(lang):
        lines = []
        for ex in exemplars:
            if lang == "en":
                lines.append(
                    f"Example:\nText: {ex['source_ko']}\n"
                    f"Relation: {ex['relation']}\n"
                    f"Answer: {json.dumps(ex['slots_th'], ensure_ascii=False)}"
                )
            else:  # Korean
                lines.append(
                    f"예시:\n문장: {ex['source_ko']}\n"
                    f"관계: {ex['relation']}\n"
                    f"답변: {json.dumps(ex['slots_th'], ensure_ascii=False)}"
                )
        return "\n\n".join(lines)

    en_fewshot = few_shot_block("en")
    ko_fewshot = few_shot_block("ko")

    # --- Resume: keep anything already computed in the new file.
    results_by_id = {}
    if os.path.exists(NEW_RESULTS_FILE):
        with open(NEW_RESULTS_FILE, "r", encoding="utf-8") as f:
            for row in json.load(f):
                results_by_id[row["id"]] = row
    for row in old_results:
        results_by_id.setdefault(row["id"], dict(row))

    done = sum(
        1
        for r in results_by_id.values()
        if "ko_native_2step" in r and "en_direct_3shot" in r and "ko_direct_3shot" in r
    )
    print(f"Exemplars (excluded from the 97-item 3-shot report): {exemplar_ids}")
    print(f"Already complete: {done}/{len(bench)}")

    for i, item in enumerate(bench, 1):
        ko_txt, rel = item["source_ko"], item["relation"]
        row = results_by_id.get(item["id"])
        if row is None:
            row = {"id": item["id"], "domain": item["domain"], "gt_th": item["slots_th"]}
            results_by_id[item["id"]] = row
        if "ko_native_2step" in row and "en_direct_3shot" in row and "ko_direct_3shot" in row:
            continue

        # 1. ko_native_2step — Korean prompts in both steps.
        if "ko_native_2step" not in row:
            s1_ko = ask_llm(
                f"다음 한국어 문장에서 '{rel}' 관계의 주체(subject)와 대상(object)을 추출하세요. "
                f"결과는 반드시 한국어 값으로 된 유효한 JSON('subject', 'object' 키)만 출력하세요.\n문장: {ko_txt}"
            )
            row["ko_native_s1"] = s1_ko
            row["ko_native_2step"] = ask_llm(
                f"이 JSON의 값을 태국어로 번역하세요. "
                f"'subject'와 'object' 키를 가진 유효한 JSON만 출력하세요:\n{s1_ko}"
            )

        # 2. en_direct_3shot — English prompt + 3 examples.
        if "en_direct_3shot" not in row:
            p_en_3 = (
                f"{en_fewshot}\n\n"
                f"Extract the subject and object for relation '{rel}' from the Korean text. "
                f"Return ONLY valid JSON with keys 'subject' and 'object' in Thai.\nText: {ko_txt}"
            )
            row["en_direct_3shot"] = ask_llm(p_en_3)

        # 3. ko_direct_3shot — Korean prompt + the SAME 3 examples.
        if "ko_direct_3shot" not in row:
            p_ko_3 = (
                f"{ko_fewshot}\n\n"
                f"다음 한국어 문장에서 '{rel}' 관계의 주체(subject)와 대상(object)을 추출하세요. "
                f"결과는 반드시 태국어 값으로 된 유효한 JSON('subject', 'object' 키)만 출력하세요.\n문장: {ko_txt}"
            )
            row["ko_direct_3shot"] = ask_llm(p_ko_3)

        if i % 10 == 0:
            with open(NEW_RESULTS_FILE, "w", encoding="utf-8") as f:
                json.dump(
                    [results_by_id[it["id"]] for it in bench],
                    f, ensure_ascii=False, indent=2,
                )
            print(f"Processed {i}/{len(bench)} samples (checkpoint saved)...")

    with open(NEW_RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(
            [results_by_id[it["id"]] for it in bench],
            f, ensure_ascii=False, indent=2,
        )
    print(f"Saved {NEW_RESULTS_FILE} ({len(bench)} samples).")
    print(f"Exemplar ids used for few-shot: {exemplar_ids}")


if __name__ == "__main__":
    main()
