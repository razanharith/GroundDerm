# GroundDerm: Training-Free Spatially-Verified Concept-Based Explanations from Vision–Language Models for Dermoscopic Skin Lesion Diagnosis

## Overview

GroundDerm is a training-free pipeline that checks a concept-based explanation against the image before it is used. A frozen vision–language model scores eight dermoscopic concepts. A heatmap explains the decision behind each concept call, and the call is withdrawn if too little of this evidence lies in the lesion. A frozen language model then reads the remaining concepts and answers nevus or melanoma.

**No training | 8 dermoscopic concepts | 2 datasets, 1,211 images | 3 encoders | 256-state language model audit | 2.30 s per image on an Apple M3 Pro**

- **The explanation improves.** With BiomedCLIP, the share of correct calls among the concepts reported as present rises from **20.0% to 32.9%** on PH² and from **29.7% to 37.6%** on Derm7pt (exploratory analysis).
- **The diagnosis does not reliably improve.** On Derm7pt, melanoma sensitivity is 59.9% with the 3-bit language model and 67.1% at 16 bits, against 74.6% for the unverified Two-Step baseline at both precisions, while specificity rises by 14.0 and 8.6 points. No change in balanced accuracy is resolved.
- **The effect depends on the models.** On PH², verification changes balanced accuracy by −9.4 to +11.2 points, depending on the encoder and the language model.

> **Research use only.** GroundDerm is not a diagnostic tool.

> **Note on earlier results.** The 87.34% balanced accuracy on PH² shown in earlier versions of this page is withdrawn. It came from an evaluation in which retrieved examples could contain the test image. The results below replace it.

## Architecture

![GroundDerm framework](framework.png)

*GroundDerm on one PH² melanoma, selected by a fixed rule. Blue: verification. Orange: causal test. Green: audit of the language model. In this case the pipeline answers nevus although the expert label is melanoma.*

```
Dermoscopic image (224×224) + lesion mask
    ↓
    Stage 1  Concept scoring     8 concepts × 3 templates, 2 references → s_k → present / absent
    Stage 2  Attribution         GradCAM on the logit of the call       → heatmap H_k (last 4 ViT blocks)
    Stage 3  Reliability         coverage × confidence                  → r_k → tier
    Stage 4  Graduated prompt    one tagged line per concept            → withdrawn calls are [INCONCLUSIVE]
    Stage 5  Diagnosis           frozen language model, answer A or B   → nevus / melanoma
```

## Key Modules

**Stage 1: Concept Scoring** (`r3/scoring.py`, `r3/encoders.py`)
Each concept has three text templates and two contrastive references. The score is the softmax probability of the concept against its references, averaged over the templates. A concept is called present if $s_k \geq 0.5$ and absent otherwise.

**Stage 2: Decision-Aligned Attribution** (`r3/scoring.py`)
The usual heatmap explains the similarity between the image and one prompt. Ours explains the decision itself, with all templates and references. For a concept called absent, the sign is reversed, so the map shows the evidence for absence:

```math
d_k = \log\frac{s_k}{1-s_k}, \qquad g_k = y_k d_k, \qquad y_k = \pm 1
```

**Stage 3: Reliability and Tiers** (`r3/verify.py`)
The reliability is the share of the heatmap that lies in the lesion mask $M$, multiplied by the confidence of the call:

```math
r_k = \frac{\sum_{i,j} H_k(i,j)\,M(i,j)}{\sum_{i,j} H_k(i,j)} \times \max(s_k,\, 1-s_k)
```

| Tier | Condition | Tag in the prompt |
|------|-----------|-------------------|
| Verified | r ≥ 0.50 | `[PRESENT/ABSENT \| HIGH CONFIDENCE]` |
| Partly verified | 0.25 ≤ r < 0.50 | `[PRESENT/ABSENT \| MODERATE CONFIDENCE]` |
| Unverified | r < 0.25 | `[INCONCLUSIVE]` |

**Stages 4 and 5: Graduated Prompt and Diagnosis** (`r3/diagnose.py`, `r3/llm.py`)
MMed-Llama-3-8B reads the tagged concepts. Decoding is deterministic and restricted to A (nevus) or B (melanoma). The primary setting is zero-shot and uses 3-bit weights (Q3_K_M). The main comparisons are repeated at 4, 8 and 16 bits.

**Causal Test of Lesion Dependence** (`r3/vision.py`, `analysis/concepts.py`)
The lesion is filled with the colour of the surrounding skin, and the concept is scored again. If the call does not reverse, it did not depend on the lesion.

**Exhaustive Audit of the Language Model** (`r3/audit.py`)
Eight concepts that are present or absent give only 2⁸ = 256 combinations. We query the language model on all of them and measure how it reads a withdrawn finding. The audit covers MMed-Llama-3 at 3, 4 and 8 bits and Mistral-7B.

## Concept Vocabulary

| k | Concept | Related to |
|---|---------|------------|
| 1 | Typical Pigment Network | Benign |
| 2 | Atypical Pigment Network | Melanoma |
| 3 | Blue-Whitish Veil | Melanoma |
| 4 | Irregular Streaks | Melanoma |
| 5 | Regular Streaks | Benign |
| 6 | Regular Dots & Globules | Benign |
| 7 | Irregular Dots & Globules | Melanoma |
| 8 | Regression Structures | Melanoma |

## Results

Sens, Spec and BAcc (balanced accuracy) are in %. An asterisk marks a difference from GroundDerm whose 95% interval, from 10,000 paired bootstrap resamples, excludes zero. All intervals are in the paper.

### Concept Explanation (BiomedCLIP)

| Present calls that are correct (%) | PH² before | PH² after | Derm7pt before | Derm7pt after |
|---|---|---|---|---|
| All concepts | 20.0 | **32.9** | 29.7 | **37.6** |
| Without *regular streaks* | 36.5 | **44.2** | 39.6 | **42.6** |

Much of the gain comes from *regular streaks*, which BiomedCLIP reports far too often and which PH² does not annotate.

| AUROC of the reliability score for correct present calls | PH² | Derm7pt |
|---|---|---|
| Heatmap explains the similarity to one prompt | 0.802 | 0.592 |
| **Heatmap explains the decision (ours)** | **0.875** | **0.648** |

### Zero-Shot Diagnosis (BiomedCLIP, MMed-Llama-3 Q3_K_M)

| Method | PH² Sens | PH² Spec | PH² BAcc | PH² AUROC | Derm7pt Sens | Derm7pt Spec | Derm7pt BAcc | Derm7pt AUROC |
|---|---|---|---|---|---|---|---|---|
| Two-Step (our reproduction) | 75.0 | 88.8 | **81.9** | **0.862** | 74.6\* | 61.7\* | **68.1** | 0.724 |
| No verification | **80.0**\* | 83.8\* | **81.9** | 0.841 | **79.4**\* | 54.0\* | 66.7 | 0.706 |
| **GroundDerm (ours)** | 67.5 | **90.6** | 79.1 | 0.844 | 59.9 | **75.6** | 67.8 | **0.727** |

Verification trades sensitivity for specificity. No difference in BAcc or AUROC is resolved on either dataset in this setting.

### Encoders (MMed-Llama-3 Q3_K_M)

| Measure | BiomedCLIP PH² | MONET PH² | DermLIP PH² | BiomedCLIP Derm7pt | MONET Derm7pt | DermLIP Derm7pt |
|---|---|---|---|---|---|---|
| Concept detection, macro AUROC | 0.623 | **0.698** | 0.685 | 0.617 | **0.640** | 0.610 |
| Present calls that reverse without the lesion (%) | 72.2 | 66.1 | 91.0 | 76.0 | 67.6 | 78.9 |
| BAcc, Two-Step | **81.9** | 62.8 | 59.4 | **68.1** | 65.7 | 59.0 |
| BAcc, GroundDerm | **79.1** | 76.6 | 69.1 | 67.8 | **68.2** | 63.2 |
| BAcc, direct diagnosis without concepts | 58.8 | 70.6 | **80.3** | 64.6 | 68.0 | **73.9** |

With MONET and DermLIP on PH², verification raises BAcc over no verification by 11.2 and 10.9 points. On Derm7pt there is no clear gain over no verification.

### Language Models and Precision (BiomedCLIP)

| Model | Method | PH² Sens | PH² Spec | PH² BAcc | Derm7pt Sens | Derm7pt Spec | Derm7pt BAcc |
|---|---|---|---|---|---|---|---|
| MMed-Llama-3, Q3_K_M | Two-Step | 75.0 | 88.8 | 81.9 | 74.6\* | 61.7\* | 68.1 |
| MMed-Llama-3, Q3_K_M | No verification | 80.0\* | 83.8\* | 81.9 | 79.4\* | 54.0\* | 66.7 |
| MMed-Llama-3, Q3_K_M | GroundDerm | 67.5 | 90.6 | 79.1 | 59.9 | 75.6 | 67.8 |
| MMed-Llama-3, Q4_K_M | Two-Step | 75.0 | 86.9\* | 80.9\* | 75.0 | 59.9 | 67.5 |
| MMed-Llama-3, Q4_K_M | No verification | 80.0 | 85.0\* | 82.5\* | 78.6\* | 56.5\* | 67.5 |
| MMed-Llama-3, Q4_K_M | GroundDerm | 72.5 | 74.4 | 73.4 | 70.6 | 62.2 | 66.4 |
| MMed-Llama-3, Q8_0 | Two-Step | 75.0 | 86.9 | 80.9 | 74.6\* | 60.6\* | 67.6 |
| MMed-Llama-3, Q8_0 | No verification | 75.0 | 86.9 | 80.9 | 74.6\* | 60.6\* | 67.6 |
| MMed-Llama-3, Q8_0 | GroundDerm | 70.0 | 88.1 | 79.1 | 67.9 | 68.8 | 68.3 |
| MMed-Llama-3, F16 (not quantized) | Two-Step | 75.0 | 86.9 | 80.9 | 74.6\* | 60.6\* | 67.6 |
| MMed-Llama-3, F16 (not quantized) | No verification | 75.0 | 86.9 | 80.9 | 74.6\* | 60.6\* | 67.6 |
| MMed-Llama-3, F16 (not quantized) | GroundDerm | 70.0 | 88.1 | 79.1 | 67.1 | 69.2 | 68.1 |
| Mistral-7B, Q4_K_M | Two-Step | 85.0 | 65.6\* | 75.3 | 86.1\* | 41.9\* | 64.0 |
| Mistral-7B, Q4_K_M | No verification | 80.0 | 78.1\* | 79.1\* | 81.3 | 49.1 | 65.2 |
| Mistral-7B, Q4_K_M | GroundDerm | 85.0 | 54.4 | 69.7 | 79.8 | 49.8 | 64.8 |

At 8 and 16 bits, Two-Step and no verification give the same answer for every image. On Derm7pt, verification lowers sensitivity and raises specificity at all four precisions of MMed-Llama-3, so the shift is not caused by quantization. Its size does depend on the precision: at 16 bits, sensitivity is lower by 7.5 points [3.2, 11.9], about half of the loss at 3 bits.

### How the Language Model Reads a Withdrawn Finding

Number of melanoma answers in the 256-state audit that turn to nevus when one melanoma-related finding changes:

| Model | Melanoma answers | Withdrawn | Absent | Unknown (reference) |
|---|---|---|---|---|
| MMed-Llama-3, Q3_K_M | 308 | 49 | 58 | 32 |
| MMed-Llama-3, Q4_K_M | 316 | 62 | 80 | 51 |
| MMed-Llama-3, Q8_0 | 307 | 59 | 97 | 48 |
| Mistral-7B, Q4_K_M | 511 | 115 | 129 | 47 |

No audited model reads a withdrawn finding as unknown. This is the most plausible reason why the effect of verification changes from one model to another.

## Ablation Study

| Variant | PH² Sens | PH² Spec | PH² BAcc | PH² AUROC | Derm7pt Sens | Derm7pt Spec | Derm7pt BAcc | Derm7pt AUROC |
|---|---|---|---|---|---|---|---|---|
| **GroundDerm (ρ=0.5)** | 67.5 | 90.6 | 79.1 | 0.844 | 59.9 | 75.6 | 67.8 | 0.727 |
| ρ=0.3 | 75.0 | 83.8\* | 79.4 | 0.844 | 72.6\* | 63.6\* | 68.1 | 0.714 |
| ρ=0.4 | 72.5 | 85.6\* | 79.1 | 0.842 | 68.3\* | 69.2\* | 68.7 | 0.726 |
| ρ=0.6 | 65.0 | 90.6 | 77.8 | 0.869 | 51.6\* | 78.9\* | 65.3\* | 0.711 |
| Fallback restored | 67.5 | 90.6 | 79.1 | 0.876\* | 59.5 | 75.4 | 67.4 | 0.734 |
| Binary tags after verification | 75.0 | 61.3\* | 68.1\* | 0.607\* | 82.5\* | 45.7\* | 64.1\* | 0.685\* |
| Otsu masks | 57.5 | 90.6 | 74.1 | 0.865 | – | – | – | – |
| Mismatched configuration | 77.5 | 86.2 | 81.9 | 0.865 | 62.3 | 70.9\* | 66.6 | 0.714 |
| gScoreCAM instead of GradCAM | 65.0 | 88.8 | 76.9 | 0.784 | 54.8 | 75.0 | 64.9 | 0.689\* |
| Occlusion instead of GradCAM | 67.5 | 90.6 | 79.1 | 0.775\* | 54.0\* | 75.5 | 64.7 | 0.683\* |
| Calibrated concept thresholds | 62.5 | 84.4\* | 73.4 | 0.839 | – | – | – | – |
| One retrieved example (K=1) | 62.5 | 95.6\* | 79.1 | 0.824 | 42.5\* | 81.8\* | 62.1\* | 0.703 |
| Three retrieved examples (K=3) | 65.0 | 96.2\* | 80.6 | 0.865 | – | – | – | – |
| Chain of thought | 72.5 | 80.6\* | 76.6 | 0.724\* | 64.3\* | 70.4\* | 67.3 | 0.671\* |
| Chain of thought, 5 samples | 72.5 | 83.8\* | 78.1 | 0.823 | – | – | – | – |

Each row changes one choice; the mismatched configuration also uses ρ=0.35 and the fallback. A dash means not run or not applicable. The tier boundary ρ moves the operating point and does not clearly improve balanced accuracy.

## Repository Structure

```
GroundDerm/
├── r3/                    the method and its experiments
│   ├── scoring.py, encoders.py, vision.py     Stages 1 and 2, lesion removal
│   ├── verify.py                              Stage 3: coverage, reliability, tiers
│   ├── diagnose.py, llm.py                    Stages 4 and 5
│   ├── audit.py                               256-state audit of the language model
│   ├── define_tag.py, present_only.py         two alternatives to the plain tag
│   ├── prepare_wide.py, run_wide.py, wide.py,
│   │   verify_draft.cpp, answer.gbnf          16-bit language model on a computer with little memory
│   ├── make_gguf.py                           16-bit file from the released weights
│   └── stats.py                               bootstrap intervals and tests
├── analysis/              main analyses of the paper
├── datasets/              loaders for PH² and Derm7pt, concept templates
├── llm/, models/          prompt builder, tiers, Otsu segmentation
├── data/splits/           five folds, used only for retrieval and calibration
├── docs/protocol.md       dated protocol with all later changes
├── framework.png
└── requirements.txt
```

Names with R2 in the code refer to the earlier version of the method, which is kept as a comparison setting. The protocol keeps its original wording, so it names some scripts as they were called then: `r3/analyze_*.py` is now in `analysis/`, and a few small helper scripts are not included. The words in square brackets in entry D8 are the only change made for this page.

## Requirements

- Python ≥ 3.9
- PyTorch ≥ 2.0
- open_clip_torch ≥ 2.20
- transformers ≥ 4.35
- `llama-server` from [llama.cpp](https://github.com/ggml-org/llama.cpp)

```bash
pip install -r requirements.txt
```

We ran everything on an Apple M3 Pro with PyTorch and llama.cpp. On other hardware, pass `--device cuda` or `--device cpu` to `r3.vision`.

## Models

| Role | Model | Access |
|---|---|---|
| Primary encoder | BiomedCLIP ViT-B/16 | Public, downloaded automatically |
| Dermatology encoders | MONET; DermLIP ViT-B/16 | MONET is public. DermLIP is gated and non-commercial, so its weights are not included here |
| Primary language model | MMed-Llama-3-8B-EnIns (Q3_K_M, Q4_K_M, Q8_0, F16) | Public. We converted the last three from the released weights |
| Second language model | Mistral-7B-Instruct-v0.3 (Q4_K_M) | Public |

Set the paths of the GGUF files in `MODELS` in `r3/llm.py`, and the path of the DermLIP weights in `r3/encoders.py`.

## Datasets

| Dataset | Images | Melanoma | Not melanoma | Lesion masks |
|---------|--------|----------|--------------|--------------|
| PH² | 200 | 40 | 160 | Expert masks |
| Derm7pt | 1,011 | 252 | 759 | Otsu thresholding |

Both datasets must be obtained from their providers. In the zero-shot setting nothing is fitted, so every image is a test image. The expected folder layout is described at the top of `datasets/ph2.py` and `datasets/derm7pt.py`.

```bash
export GROUNDDERM_DATA=/path/to/images   # holds PH2/ and derm7pt/; default: data/images
```

## Running

```bash
# Stages 1 and 2: scores, heatmaps and lesion removal, saved in cache_r3/
python -m r3.vision --dataset ph2 --encoder biomedclip
python -m r3.vision --dataset derm7pt --encoder biomedclip

# Stages 3 to 5: reliability, prompt and diagnosis, saved in results_r3/
python -m r3.diagnose --llm mmed_q3 --set main

# Audit of the language model on all 256 states
python -m r3.audit --llm mmed_q3

# Summaries with intervals and tests, saved in analysis_r3/
python -m analysis.diagnosis
```

The 16-bit model (about 16 GB) did not fit in the memory of our computer. These steps read the answers in few passes over the weights:

```bash
# Build the checker once (needs the llama.cpp headers and library; paths for Homebrew)
c++ -O2 -std=c++17 r3/verify_draft.cpp -I"$(brew --prefix)/include" -L"$(brew --prefix)/lib" -lllama -o verify_draft

python -m r3.prepare_wide                            # prompts, and drafts from the 8-bit model
python -m r3.run_wide --llm mmed_f16                 # 16-bit answers, saved in cache_r3/
python -m r3.diagnose --llm mmed_f16 --set core      # result files

# Compare the precisions; needs --set core for mmed_q3, mmed_q4 and mmed_q8 as well
python -m analysis.f16
```

To check this method, we answered 40 prompts again with the 8-bit model, and all 40 answers were the same as with the standard code.

Use `--encoder monet` or `--encoder dermlip` for the other encoders. `--set` in `r3.diagnose` selects the experiment: `main`, `core`, `encoder`, `attribution`, `retrieval` or `cot`.

## Citation

The paper is under review in *Pattern Recognition*. If you use this code in your research, please cite:

```bibtex
@unpublished{alharith2027groundderm,
  title   = {{GroundDerm}: Training-Free Spatially-Verified Concept-Based Explanations
             from Vision--Language Models for Dermoscopic Skin Lesion Diagnosis},
  author  = {Alharith, Razan and Qasim, Kaleem Ullah and Zhang, Jiashu and Al-Huda, Zaid},
  year    = {2027},
  note    = {Under review in Pattern Recognition},
  url     = {https://github.com/razanharith/GroundDerm}
}
```

## Contact

For questions about this research, contact Razan Alharith at razanalharith@my.swjtu.edu.cn.
