# MedSLM: Controlled Architecture Study & Evaluation Suite for a 47M Biomedical Language Model

**Author:** Abhigyan Kumar Singh ([@mrabhigyan](https://github.com/mrabhigyan))

**MedSLM** is a 47-million-parameter decoder-only biomedical language model trained **from scratch** (random initialization, custom biomedical byte-level BPE tokenizer, custom training & KV-cache stack) on **903.7M cleaned PubMed & PubMed Central tokens** on a **single 8 GB laptop GPU** (NVIDIA RTX 5060 Laptop).

Alongside the final model, I designed MedSLM as a **strictly controlled architecture study**: under an identical token stream, random seed, tokenizer, and compute budget (250M tokens each), which modern architectural changes from **LLaMA** (RMSNorm, RoPE, SwiGLU) and **DeepSeek-V2** (Multi-head Latent Attention) genuinely improve a sub-50M domain language model over a **GPT-2** baseline?

> **Pre-Publication Research Artifact:** Model source code, pretraining/cleaning pipelines, and model weights are withheld pending formal publication. This repository publishes the **runnable biomedical tokenizer & statistical evaluation audit suite (`eval_suite.py`)**, custom 16k BPE tokenizer, and paired window-level evaluation artifacts for peer and hiring review. Full codebase and checkpoints are available for live walkthroughs upon request.

![MedSLM local QA, generation, and model-comparison interface](results/app_screenshot.png)

---

## Highlights

| Component | Specification & Measured Result |
|---|---|
| **Scale** | `46.94M` parameters (12 layers, $d_{\text{model}} = 512$, 8 heads, context 512, tied embeddings) |
| **Pretraining Corpus** | `1.0M` PubMed abstracts + `84k` PMC full-text papers, 4-pass cleaned & deduplicated (**`903.7M` tokens**) |
| **Biomedical Tokenizer** | Custom byte-level BPE (`16,384` vocab): `"thrombocytopenia"` = **1 token** (GPT-2 50k BPE: **7 tokens**) |
| **Controlled Ablations** | GPT-2 block (`46.48M`) vs. LLaMA block (`46.94M`) vs. LLaMA + DeepSeek MLA (`43.99M`) on identical 250M-token stream |
| **Untouched Test Set** | **`16.17` perplexity** across `2,003` unseen PMC papers (`15.35M` tokens, `29,976` windows, 0% document overlap) |
| **PubMedQA + Overlap Audit** | **`66.8%` accuracy** (`55.2%` majority baseline); **`66.9%`** on the decontaminated clean subset (6.4% corpus overlap audited) |

---

## Quick Start — Run the Evaluation & Tokenizer Audit Suite

```bash
pip install -r requirements.txt
python eval_suite.py
```

`eval_suite.py` runs in ~2 seconds on any CPU and verifies:
1. **Biomedical BPE vs. GPT-2 BPE fertility & character-per-token compression** across clinical terminology and biomedical passages, plus lossless round-trip decoding.
2. **Untouched test-set perplexities & paired bootstrap confidence intervals** across `29,976` unseen 512-token evaluation windows (`t = 298.9` for LLaMA block vs. GPT-2 baseline).
3. **PubMedQA downstream performance & pretraining-contamination audit** comparing full (`N = 500`) vs. strictly non-overlapping (`N = 468`) expert questions.

---

## Empirical Results

### 1. Controlled Architecture Comparison (250M tokens each, identical seed & data order)

| Variant | Params | Val Perplexity (Abstracts / Papers) | **Untouched Test Perplexity** (`15.3M` tok) | Paired Test Win-Rate vs. A | **KV Cache / Token / Layer** |
|---|---:|---:|---:|---:|---:|
| **A · GPT-2 Baseline** (LayerNorm, learned pos, GELU) | `46.48M` | `21.54 / 21.35` | `22.11` | — | `1,024` floats |
| **B · LLaMA-Style** (RMSNorm, RoPE, SwiGLU) | `46.94M` | **`19.79 / 19.75`** | **`20.41`** | **`96.1%`** ($t = 298.9$) | `1,024` floats |
| **C · B + DeepSeek MLA** (compressed latent KV + decoupled RoPE) | **`43.99M`** | `20.89 / 20.80` | `21.51` | `72.2%` ($t = 99.2$) | **`160` floats (`6.4x` smaller)** |
| **Final · Model B on all 903.7M tokens** | `46.94M` | **`15.55 / 15.72`** | **`16.17`** | — | `1,024` floats |

![Validation loss curves across the three controlled architectures](results/ablation_curves.png)

- **LLaMA-style block (B)** reduces untouched test perplexity by **`7.7%`** (`22.10 -> 20.40`, $\Delta\text{loss} = -0.0800$ nats, 95% bootstrap CI `[-0.0805, -0.0794]`) at equal parameter count and leads at every checkpoint.
- **Multi-head Latent Attention (C)** retains ~35% of the modern block's perplexity gain over GPT-2 while cutting **real measured KV-cache memory by `6.4x`** (`160` vs. `1,024` values/token/layer) with `6.3%` fewer parameters.

### 2. Full-Epoch Scaling (`903.7M` tokens)

![Full 903.7M-token training and validation trajectory](results/final_B_curves.png)

### 3. PubMedQA Fine-Tuning & Decontamination Audit

Because PubMed abstracts were part of pretraining, I explicitly audited 13-gram / abstract overlap between the 903.7M-token pretraining corpus and the 500 held-out PubMedQA expert test questions (`32 / 500 = 6.4%` overlapped) and scored both subsets separately:

| Evaluation Setting | All Expert Questions (`N = 500`) | **Clean Non-Overlapping Subset (`N = 468`)** |
|---|---:|---:|
| Majority-class baseline (`"yes"`) | `55.2%` | `54.5%` |
| Pretrained MedSLM (zero-shot, no QA tuning) | `55.0%` | `54.3%` |
| **Two-stage answer-loss fine-tuned MedSLM** | **`66.8%`** | **`66.9%`** |

Accuracy on the strictly clean subset (`66.9%`) matches the overall test set (`66.8%`), confirming the gain comes from biomedical reasoning transfer rather than pretraining memorization.

---

## Repository Contents

```text
eval_suite.py               Runnable biomedical tokenizer & statistical benchmark audit script
requirements.txt            Minimal dependency (`tokenizers`) to run eval_suite.py
tokenizer/
  tokenizer.json            Trained 16,384-token byte-level biomedical BPE tokenizer
results/
  eval_*.json               Validation & untouched 2,003-paper test perplexities for A, B, C, Final
  paired_abl_*.json         Window-level paired t-tests & bootstrap 95% CIs (29,976 test windows)
  pubmedqa_results.json     PubMedQA metrics across all (N=500) and decontaminated (N=468) splits
  *_curves.png              Controlled ablation & 903.7M-token training curves
  app_screenshot.png        Local inference & safety-guardrail demo interface
LICENSE                     All Rights Reserved (pre-publication research artifact notice)
```

---

## Copyright & Notice

Copyright © 2026 **Abhigyan Kumar Singh** ([@mrabhigyan](https://github.com/mrabhigyan)). All rights reserved. Research model only — never use for clinical or medical advice.
