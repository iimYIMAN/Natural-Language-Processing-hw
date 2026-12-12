# Limitations of Cross-Lingual Information Extraction in Multilingual LLMs

Code and diagnostic dataset for **CSE4057 (Natural Language Processing) HW2**, Hanyang University.

## 1. Environment Setup
- **Hardware**: MacBook Air (Apple Silicon M-series, 8GB Unified Memory)
- **OS & Python**: macOS, Python 3.12
- **Model**: `mlx-community/Qwen2.5-3B-Instruct-4bit` (Greedy decoding, `temperature=0.0`, `max_tokens=128`)

Install dependencies on a fresh machine:
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## 2. Quick Reproduction (Tables 1, 2 & Failure Cases)
To reproduce **Table 1**, **Table 2**, and the **Sampled Failure Cases** directly from the saved model outputs (`experiment_results.json`):

```bash
python3 3_evaluate.py
```

## 3. Full Pipeline Reproduction (From Scratch)
To rebuild the dataset from `klue/klue` and re-run all 5 experimental conditions locally on Apple Silicon:

```bash
python3 1_build_dataset.py      # Generates raw_100_ko.json
python3 2_run_experiments.py    # Generates benchmark_100_clean.json & experiment_results.json
python3 3_evaluate.py           # Computes metrics and 95% Bootstrap CIs
```

## 4. Random Seeds & Determinism
- **LLM Decoding**: Deterministic greedy decoding (`temperature=0.0`).
- **Bootstrap Resampling (Table 2)**: `seed=42` (`n_boot=1000` in `numpy.random.default_rng(42)`).
- **Failure Case Sampling (Table 3)**: `random.seed(42)`.

## 5. HW3 Additions

HW3 extends HW2 following the Revision Plan in the HW2 paper.

### 5.1 New conditions on Qwen2.5-3B (local, MLX)
Adds `ko_native_2step` (Korean prompts in both steps), `en_direct_3shot`,
and `ko_direct_3shot`, plus chrF scoring. Ground truth is read from
`benchmark_100_clean.json` and is not re-translated.

```bash
python3 4_run_hw3_conditions.py   # writes experiment_results_hw3.json (resumable)
python3 3_evaluate_hw3.py         # 8 conditions, chrF, bootstrap CIs, FP audit sample
```

### 5.2 Larger models (Google Colab, T4 GPU)
Runs the same 8 conditions on Qwen2.5-7B-Instruct and
Llama-3.1-8B-Instruct with Hugging Face transformers. On a free T4 the
7B/8B models do not fit in FP16, so 4-bit NF4 quantization is used and
recorded in the `.meta.json` file next to each result file.

```bash
pip install transformers accelerate bitsandbytes
python3 5_run_larger_models_colab.py --model qwen7b --preset full
python3 5_run_larger_models_colab.py --model llama8b --preset full  # gated: HF licence + login first
python3 6_evaluate_larger_models.py experiment_results_qwen7b.json
python3 6_evaluate_larger_models.py experiment_results_llama8b.json
```

### 5.3 Soft-match audit
`soft_match_audit_all_credited_slots.csv` lists every slot credited by the
substring soft-match metric across the 8 conditions on Qwen2.5-3B
(80 slots), manually labelled T (correct) or F (false positive):
48 T / 32 F, i.e. a 40% false-positive rate among credited slots.
