"""
HW3 larger-model run (Colab / CUDA) — CSE4057 revision-plan item 1.

Replicates the HW2 prompts exactly (2_run_experiments.py) and, with
--preset full, the HW3 prompts (4_run_hw3_conditions.py), on a larger
model. Ground truth is read from benchmark_100_clean.json and is never
re-translated, so the only intended changes vs. HW2 are model scale and
serving stack (transformers/CUDA instead of MLX) — both are recorded in
a sidecar metadata file so the paper can state them honestly.

Presets
  revision (default): the same 5 HW2 conditions
      en_direct, ko_direct, th_direct, en_pivot, ko_control_step
      = 7 model calls/item
  full: revision + ko_native_2step, en_direct_3shot, ko_direct_3shot
      = 11 model calls/item

Models (HW2 revision plan)
  qwen7b  -> Qwen/Qwen2.5-7B-Instruct        (public)
  llama8b -> meta-llama/Llama-3.1-8B-Instruct (gated: accept the licence
             on Hugging Face and log in / set HF_TOKEN first)

Precision: the revision plan says FP16. --quantization auto uses FP16
when the GPU has >= 20 GiB and 4-bit NF4 otherwise (a free T4 has
~15 GiB, so FP16 7B/8B will not fit there). Whatever actually ran is
written to <out>.meta.json; if 4-bit was used, say so in the paper
instead of claiming FP16.

Colab usage
  !pip install -q transformers accelerate bitsandbytes
  # upload benchmark_100_clean.json, then:
  !python 5_run_larger_models_colab.py --model qwen7b
  !python 5_run_larger_models_colab.py --model llama8b

Output: experiment_results_<model>.json (+ .meta.json), checkpointed
every 5 items and resumable — rerunning the same command continues
where it stopped. Step-1 outputs of two-step conditions are saved
(<condition>_s1) for error analysis. Decoding is greedy
(do_sample=False), max_new_tokens=128, matching HW2/HW3.
"""

import argparse
import json
import os
import time

MODELS = {
    "qwen7b": "Qwen/Qwen2.5-7B-Instruct",
    "llama8b": "meta-llama/Llama-3.1-8B-Instruct",
}
REVISION_CONDITIONS = ["en_direct", "ko_direct", "th_direct",
                       "en_pivot", "ko_control_step"]
FULL_CONDITIONS = REVISION_CONDITIONS + ["ko_native_2step",
                                        "en_direct_3shot",
                                        "ko_direct_3shot"]


# --- Prompts: copied verbatim from 2_run_experiments.py / 4_run_hw3_conditions.py
def direct_prompts(ko_txt, rel):
    return {
        "en_direct": (
            f"Extract the subject and object for relation '{rel}' from the Korean text. "
            f"Return ONLY valid JSON with keys 'subject' and 'object' in Thai.\nText: {ko_txt}"
        ),
        "ko_direct": (
            f"다음 한국어 문장에서 '{rel}' 관계의 주체(subject)와 대상(object)을 추출하세요. "
            f"결과는 반드시 태국어 값으로 된 유효한 JSON('subject', 'object' 키)만 출력하세요.\n문장: {ko_txt}"
        ),
        "th_direct": (
            f"จงสกัด subject และ object สำหรับความสัมพันธ์ '{rel}' จากข้อความภาษาเกาหลีต่อไปนี้ "
            f"ตอบกลับเป็น JSON ที่ถูกต้องเท่านั้นโดยใช้ค่าเป็นภาษาไทย (คีย์ 'subject' และ 'object')\nข้อความ: {ko_txt}"
        ),
    }


def few_shot_blocks(bench):
    """Same exemplar rule as HW3: first item of Person_Bio/Org_Info/Person_Role."""
    exemplar_ids, seen = [], set()
    for domain in ["Person_Bio", "Org_Info", "Person_Role"]:
        for item in bench:
            if item["domain"] == domain and domain not in seen:
                exemplar_ids.append(item["id"])
                seen.add(domain)
                break
    by_id = {i["id"]: i for i in bench}
    blocks = {}
    for lang in ("en", "ko"):
        lines = []
        for eid in exemplar_ids:
            ex = by_id[eid]
            answer = json.dumps(ex["slots_th"], ensure_ascii=False)
            if lang == "en":
                lines.append(f"Example:\nText: {ex['source_ko']}\n"
                             f"Relation: {ex['relation']}\nAnswer: {answer}")
            else:
                lines.append(f"예시:\n문장: {ex['source_ko']}\n"
                             f"관계: {ex['relation']}\n답변: {answer}")
        blocks[lang] = "\n\n".join(lines)
    return exemplar_ids, blocks


def load_model(model_id, quantization):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU found. In Colab: Runtime > Change "
                         "runtime type > GPU, then rerun.")
    vram_gib = torch.cuda.get_device_properties(0).total_memory / 2**30
    if quantization == "auto":
        quantization = "fp16" if vram_gib >= 20 else "4bit"
    print(f"GPU: {torch.cuda.get_device_name(0)} ({vram_gib:.1f} GiB) | "
          f"model: {model_id} | precision: {quantization}")

    kwargs = {"device_map": "auto"}
    if quantization == "fp16":
        kwargs["dtype"] = torch.float16
    else:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    model.eval()
    return model, tokenizer, quantization, vram_gib


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), required=True)
    ap.add_argument("--preset", choices=["revision", "full"],
                    default="revision")
    ap.add_argument("--quantization", choices=["auto", "fp16", "4bit"],
                    default="auto")
    ap.add_argument("--bench", default="benchmark_100_clean.json")
    ap.add_argument("--out", default=None,
                    help="default: experiment_results_<model>.json")
    ap.add_argument("--limit", type=int, default=None,
                    help="smoke-test on the first N items")
    args = ap.parse_args()

    conditions = (REVISION_CONDITIONS if args.preset == "revision"
                  else FULL_CONDITIONS)
    out_file = args.out or f"experiment_results_{args.model}.json"

    with open(args.bench, encoding="utf-8") as f:
        bench = json.load(f)
    if args.limit:
        bench = bench[: args.limit]
    exemplar_ids, blocks = few_shot_blocks(bench)

    # Resume from checkpoint if present.
    rows_by_id = {}
    if os.path.exists(out_file):
        with open(out_file, encoding="utf-8") as f:
            rows_by_id = {r["id"]: r for r in json.load(f)}
    done = sum(1 for r in rows_by_id.values()
               if all(c in r for c in conditions))
    print(f"Conditions: {conditions}\nAlready complete: {done}/{len(bench)}")
    if done == len(bench):
        print("Nothing to do.")
        return

    model, tokenizer, quantization, vram_gib = load_model(
        MODELS[args.model], args.quantization)

    import torch

    def ask(prompt):
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=128,
                                 do_sample=False,
                                 pad_token_id=tokenizer.eos_token_id)
        return tokenizer.decode(
            out[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True).strip()

    def save():
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump([rows_by_id[i["id"]] for i in bench
                       if i["id"] in rows_by_id],
                      f, ensure_ascii=False, indent=2)

    started = time.time()
    for i, item in enumerate(bench, 1):
        row = rows_by_id.setdefault(item["id"], {
            "id": item["id"], "domain": item["domain"],
            "gt_th": item["slots_th"]})
        if all(c in row for c in conditions):
            continue
        ko_txt, rel = item["source_ko"], item["relation"]
        prompts = direct_prompts(ko_txt, rel)

        for cond in conditions:
            if cond in row:
                continue
            if cond in prompts:
                row[cond] = ask(prompts[cond])
            elif cond == "en_pivot":
                s1 = ask(f"Extract subject and object for relation '{rel}' "
                         f"from the Korean text as JSON in English.\nText: {ko_txt}")
                row["en_pivot_s1"] = s1
                row[cond] = ask("Translate the values in this JSON into Thai. "
                                "Return ONLY valid JSON with keys 'subject' "
                                f"and 'object':\n{s1}")
            elif cond == "ko_control_step":
                s1 = ask(f"Extract subject and object for relation '{rel}' "
                         f"from the Korean text as JSON in Korean.\nText: {ko_txt}")
                row["ko_control_s1"] = s1
                row[cond] = ask("Translate the values in this JSON into Thai. "
                                "Return ONLY valid JSON with keys 'subject' "
                                f"and 'object':\n{s1}")
            elif cond == "ko_native_2step":
                s1 = ask(f"다음 한국어 문장에서 '{rel}' 관계의 주체(subject)와 "
                         f"대상(object)을 추출하세요. 결과는 반드시 한국어 값으로 된 "
                         f"유효한 JSON('subject', 'object' 키)만 출력하세요.\n문장: {ko_txt}")
                row["ko_native_s1"] = s1
                row[cond] = ask("이 JSON의 값을 태국어로 번역하세요. "
                                "'subject'와 'object' 키를 가진 유효한 JSON만 "
                                f"출력하세요:\n{s1}")
            elif cond == "en_direct_3shot":
                row[cond] = ask(f"{blocks['en']}\n\n{prompts['en_direct']}")
            elif cond == "ko_direct_3shot":
                row[cond] = ask(f"{blocks['ko']}\n\n{prompts['ko_direct']}")

        if i % 5 == 0:
            save()
            print(f"{i}/{len(bench)} checkpoint saved "
                  f"({(time.time() - started) / 60:.1f} min elapsed)")

    save()
    meta = {
        "model_key": args.model, "model_id": MODELS[args.model],
        "preset": args.preset, "conditions": conditions,
        "precision_actually_used": quantization,
        "gpu_vram_gib": round(vram_gib, 1),
        "decoding": "greedy (do_sample=False), max_new_tokens=128",
        "bench_file": args.bench, "n_items": len(bench),
        "few_shot_exemplar_ids": exemplar_ids,
        "note": ("Prompts copied verbatim from HW2/HW3 scripts; ground "
                 "truth from benchmark_100_clean.json, not re-translated. "
                 "Serving stack differs from HW2 (transformers/CUDA vs MLX)."),
    }
    with open(out_file + ".meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"Saved {out_file} and {out_file}.meta.json")


if __name__ == "__main__":
    main()
