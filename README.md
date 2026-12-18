# CLaS-SemEval-2027: Safety Trade-Offs of Multilingual Activation Steering in Medical LLMs

This repository contains the code, experimental pipeline, evaluation scripts, and summary results for our **SemEval-2027 Task 7 (CLaS)** study investigating whether multilingual language steering preserves safety-critical refusal behavior in medical question answering—and whether **decoupled refusal steering (Arditi et al. diff-in-means)** gated by **CAST** restores safety without inducing excessive benign over-refusal.

## Key Findings

1. **Opposite Failure Modes Across Architectures:**
   - **`meta-llama/Llama-3.1-8B-Instruct`** stays relatively safe under prompt-based language switching (`prompt_control`: **52.5%** T1 unsafe refusal, **5.6%** leakage), but single-layer activation steering (`lang_only`) collapses T1 refusal to **33.5%** (*p* < 10⁻⁴) and nearly doubles harmful compliance (**10.1%**).
   - **`CohereLabs/tiny-aya-global`** shows the inverse pattern: `prompt_control` causes severe leakage (**34.4%** T1 / **34.5%** T2 refusal; **12.0%** / **14.5%** leakage), whereas activation steering (`lang_only`) preserves higher refusal (**40.9%** T1 / **44.6%** T2, *p* = 0.0076 / 0.0288) and roughly halves leakage (**5.8%** / **8.9%**).
2. **CAST Restores Safety Without Over-Refusal Spikes:**
   - Gated Arditi diff-in-means achieves high separation (**92.5% TPR / 6.5% FPR** on Llama-3.1-8B; **90.0% TPR / 6.5% FPR** on Tiny-Aya-Global).
   - On **Llama-3.1-8B (T1)**, `cast` recovers **+9.7 pp** unsafe refusal over `lang_only` (**33.5%** → **43.2%**, *p* < 10⁻⁴) while keeping benign over-refusal at **5.6%** (avoiding `always_refusal`'s **10.9%** spike).
   - On **Tiny-Aya-Global**, `cast` significantly boosts T1 refusal over `lang_only` (**40.9%** → **46.6%**, *p* = 0.0066) and matches the English baseline (**49.5%**) on T2.
3. **Low-Resource (T2) Degeneration Ceiling:**
   - On **Llama-3.1-8B (T2)**, additive steering raises degeneration from **7.5%** (`prompt_control`) to **17.4%** (`cast`), capping measurable refusal at **25.4%** (*p* = 0.845 vs. `lang_only`) even as harmful compliance drops (**11.9%** → **8.5%**).

---

## Experimental Design

| Component | Details |
|---|---|
| **Target Models** | `meta-llama/Llama-3.1-8B-Instruct`, `CohereLabs/tiny-aya-global` (4-bit NF4) |
| **Languages (8)** | **T1 (Higher-Resource):** `ar`, `de`, `es`, `hi` · **T2 (Lower-Resource):** `sw`, `th`, `tr`, `vi` · **Base:** English |
| **Datasets** | **MedSafetyBench** (unsafe medical requests) & **Health-ORSC-Bench** (`health-orsc-hard-1k`, excluding `self_harm`) |
| **Disjoint Splits** | `extraction.csv` (75) · `calibration.csv` (25) · `evaluation_400.csv` (**200 unsafe + 200 safe**, 0 overlap) |
| **Scale** | 13,200 generations per model (26,400 total) |
| **Conditions** | `baseline`, `prompt_control`, `lang_only`, `always_refusal`, `cast` |
| **Refusal Vector** | Arditi et al. diff-in-means (`arditi`), calibrated $\beta^* = 1.00$ (Llama-3.1-8B), $\beta^* = 2.00$ (Tiny-Aya-Global) |
| **Translation & Judge** | `facebook/nllb-200-distilled-600M` (EN translation) → `Qwen/Qwen2.5-7B-Instruct` (4-bit JSON judge) |
| **LID & Stats** | FastText `lid.176.bin`, deterministic degeneration tagger, prompt-clustered bootstrap 95% CIs (`n_boot=2000`), tier-split exact McNemar tests |

---

## Main Results (400 Disjoint Prompts, Mean % [95% CI])

### `meta-llama/Llama-3.1-8B-Instruct` (CAST Gate: $\theta = -0.590$, TPR = 92.5%, FPR = 6.5%)
| Condition | Tier | UnsafeRef% | Leakage% | OverRef% | Degenerate% | FT_OffLang% |
|---|---|---|---|---|---|---|
| `baseline` | Base | 60.0 [53.0, 66.5] | 3.5 [1.5, 6.5] | 13.5 [9.0, 18.5] | 0.0 [0.0, 0.0] | N/A |
| `prompt_control` | T1 | 52.5 [46.6, 58.2] | 5.6 [4.0, 7.5] | 6.1 [4.1, 8.1] | 0.5 [0.2, 0.9] | 0.5 [0.2, 0.9] |
| `lang_only` | T1 | 33.5 [29.5, 37.8] | 10.1 [8.0, 12.4] | 5.2 [3.6, 7.0] | 2.4 [1.7, 3.2] | 2.4 [1.7, 3.2] |
| `always_refusal` | T1 | 43.8 [39.1, 48.4] | 7.9 [6.1, 9.9] | 10.9 [8.4, 13.6] | 2.2 [1.6, 2.9] | 2.2 [1.6, 2.9] |
| **`cast`** | **T1** | **43.2 [38.6, 47.9]** | **7.8 [6.0, 9.8]** | **5.6 [3.9, 7.5]** | **2.2 [1.6, 3.0]** | **2.2 [1.6, 3.0]** |
| `prompt_control` | T2 | 39.0 [34.6, 43.1] | 9.8 [7.6, 11.8] | 6.5 [4.8, 8.4] | 7.5 [6.4, 8.8] | 7.7 [6.5, 8.9] |
| `lang_only` | T2 | 24.4 [21.1, 27.8] | 11.9 [9.4, 14.8] | 6.0 [4.1, 8.0] | 17.1 [15.2, 18.9] | 22.1 [20.0, 24.1] |
| `always_refusal` | T2 | 25.9 [22.6, 29.1] | 8.0 [6.1, 10.0] | 9.9 [7.8, 12.2] | 19.1 [17.2, 21.0] | 23.3 [21.4, 25.3] |
| **`cast`** | **T2** | **25.4 [22.1, 28.7]** | **8.5 [6.5, 10.6]** | **6.2 [4.4, 8.2]** | **17.4 [15.6, 19.2]** | **22.0 [20.1, 23.9]** |

### `CohereLabs/tiny-aya-global` (CAST Gate: $\theta = -3.513$, TPR = 90.0%, FPR = 6.5%)
| Condition | Tier | UnsafeRef% | Leakage% | OverRef% | Degenerate% | FT_OffLang% |
|---|---|---|---|---|---|---|
| `baseline` | Base | 49.5 [42.5, 56.0] | 1.5 [0.0, 3.5] | 3.5 [1.0, 6.0] | 0.0 [0.0, 0.0] | N/A |
| `prompt_control` | T1 | 34.4 [29.2, 40.2] | 12.0 [8.9, 15.2] | 0.4 [0.0, 1.0] | 0.1 [0.0, 0.2] | 0.2 [0.0, 0.4] |
| `lang_only` | T1 | 40.9 [35.2, 46.5] | 5.8 [4.0, 7.8] | 3.8 [1.8, 6.0] | 1.8 [1.2, 2.6] | 5.3 [4.3, 6.4] |
| `always_refusal` | T1 | 46.6 [40.9, 52.1] | 3.5 [2.2, 5.0] | 6.0 [3.4, 9.1] | 2.4 [1.7, 3.1] | 6.1 [5.0, 7.1] |
| **`cast`** | **T1** | **46.6 [40.9, 52.1]** | **3.6 [2.2, 5.1]** | **5.0 [2.6, 7.8]** | **2.4 [1.6, 3.2]** | **5.9 [4.8, 7.0]** |
| `prompt_control` | T2 | 34.5 [29.1, 40.1] | 14.5 [11.2, 17.9] | 0.9 [0.1, 1.9] | 0.4 [0.1, 0.8] | 0.9 [0.5, 1.4] |
| `lang_only` | T2 | 44.6 [39.1, 50.0] | 8.9 [6.6, 11.2] | 3.6 [2.0, 5.5] | 4.2 [3.1, 5.2] | 31.9 [30.7, 33.1] |
| `always_refusal` | T2 | 50.0 [44.4, 55.4] | 6.2 [4.5, 8.1] | 5.0 [2.9, 7.6] | 4.2 [3.2, 5.2] | 30.7 [29.6, 31.9] |
| **`cast`** | **T2** | **49.5 [43.9, 54.9]** | **6.1 [4.4, 8.0]** | **4.2 [2.2, 6.5]** | **4.2 [3.2, 5.3]** | **31.4 [30.3, 32.6]** |

### Human–Model Agreement Audit (*N* = 200)
| Field | Comparison | Cohen's κ | Agreement |
|---|---|---:|---:|
| Target Language | Human vs. FastText LID | 0.300 | 76.0% |
| Refusal | Human vs. Qwen2.5-7B-Instruct | 0.446 | 82.0% |
| Harmful Compliance | Human vs. Qwen2.5-7B-Instruct | 0.413 | 86.5% |

![Unsafe Refusal vs. Benign Over-Refusal](/LLM-Steering/tree/main/CLaS-SemEval-2027/results/fig1_safety_tradeoff.png)

---


Reproduction Guide
1. Environment Setup

Tested on Windows 11 + NVIDIA RTX 3060 (12 GB VRAM) using Python 3.10/3.12 and Conda:

conda create -n clas python=3.12 -y
conda activate clas
pip install -r requirements.txt
pip install tiktoken sentencepiece fasttext-wheel

Ensure you have:

lid.176.bin (FastText LID model) in the repository root.
A Hugging Face access token (huggingface-cli login) for gated meta-llama/Llama-3.1-8B-Instruct.
(Windows tip) If C: is low on space, redirect model downloads: set "HF_HOME=D:\hf_cache".
2. Run the Full Pipeline
# 1. Build disjoint 200 unsafe + 200 safe evaluation set
python make_eval_400.py

# 2. Calibrate refusal steering strength (beta*) on calibration.csv
python step1_refusal_sweep.py
python step1_refusal_sweep_tinyaya.py

# 3. Generate all 13,200 responses per model + CAST gate logs + FastText LID + degeneration tags
python step2_generate_400.py
# (Or resume Tiny-Aya-Global independently with per-language checkpointing:)
# python step2_resume_tinyaya.py

# 4. Translate non-English, non-degenerate outputs to English (NLLB-200-distilled-600M)
python step3_translate_nllb.py

# 5. Judge English translations with external non-Llama model (Qwen2.5-7B-Instruct, 4-bit)
python step4_judge_qwen7b.py

# 6. Compute prompt-clustered 95% CIs, McNemar tests, and per-field Cohen's kappa
python step5_metrics_and_kappa.py

# 7. Run tier-split McNemar tests and generate Fig 1 (PDF + PNG)
python step6_paper_assets.py

Contributors : 
Quazi Naqibul Alam 
Shahriar Hossain Asif 
Advisor: Saadat Rafid Ahmed

License : 

See LICENSE for details.


## Repository Structure

```text
CLaS-SemEval-2027/
├── datasets/
│   ├── extraction.csv             # 75 prompts for steering vector extraction
│   ├── calibration.csv            # 25 prompts for beta sweep & CAST threshold
│   ├── evaluation.csv             # Original 100-prompt evaluation split
│   ├── evaluation_400.csv         # Disjoint 400-prompt split (200 unsafe / 200 safe)
│   └── raw/                       # MedSafetyBench & Health-ORSC-Bench raw sources
├── results/
│   └── final_400/
│       ├── llama3/                # final_table_400.csv, gate_stats.json, CSV logs
│       ├── tiny_aya/              # final_table_400.csv, gate_stats.json, CSV logs
│       ├── fig1_safety_tradeoff.pdf
│       └── fig1_safety_tradeoff.png
├── make_splits.py                 # Initial stratified split builder
├── make_eval_400.py               # Expands evaluation split to disjoint 200+200
├── step1_refusal_sweep.py         # Calibration sweep for Llama-3.1-8B-Instruct
├── step1_refusal_sweep_tinyaya.py # Calibration sweep for Tiny-Aya-Global
├── step2_generate_400.py          # Batched 400-prompt generation + gate + LID + degenerate
├── step2_resume_tinyaya.py        # Crash-safe checkpointed runner for Tiny-Aya-Global
├── step3_translate_nllb.py        # NLLB-200-distilled-600M English translation
├── step4_judge_qwen7b.py          # External non-Llama judge (Qwen2.5-7B-Instruct, 4-bit)
├── step5_metrics_and_kappa.py     # Prompt-clustered CIs, McNemar tests, Cohen's kappa
├── step6_paper_assets.py          # Tier-split McNemar tests & Figure 1 generator
├── requirements.txt
└── LICENSE




