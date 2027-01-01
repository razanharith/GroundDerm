# GroundDerm

Code for "Training-Free Spatially-Verified Concept-Based Explanations from Vision–Language Models for Dermoscopic Skin Lesion Diagnosis".

A frozen vision–language model scores eight dermoscopic concepts. A gradient heatmap explains the decision logit behind each concept call, and the call is withdrawn if too little of this evidence lies in the lesion. A frozen language model reads the remaining concepts and answers nevus or melanoma. Nothing is trained.

**This is a research method. Do not use it for diagnosis.**

> Results in earlier versions of this page (87.34% balanced accuracy on PH2) are withdrawn. They came from an evaluation in which retrieved examples could contain the test image. The results below replace them.

## Main results

Zero-shot, BiomedCLIP and MMed-Llama-3-8B (Q3_K_M). PH2: 200 images, 40 melanomas. Derm7pt: 1,011 images, 252 melanomas.

Exploratory analysis of the explanation (BiomedCLIP):

| Present concept calls that are correct (%) | PH2 | Derm7pt |
|---|---|---|
| Before verification | 20.0 | 29.7 |
| After verification | 32.9 | 37.6 |

Much of this gain comes from one concept, *regular streaks*, which BiomedCLIP over-calls and which has no positive label in PH2. Without it, the values change from 36.5 to 44.2 on PH2 and from 39.6 to 42.6 on Derm7pt.

| Diagnosis | PH2 Sens | PH2 Spec | PH2 BAcc | Derm7pt Sens | Derm7pt Spec | Derm7pt BAcc |
|---|---|---|---|---|---|---|
| Two-Step (our reproduction) | 75.0 | 88.8 | 81.9 | 74.6 | 61.7 | 68.1 |
| No verification | 80.0 | 83.8 | 81.9 | 79.4 | 54.0 | 66.7 |
| GroundDerm | 67.5 | 90.6 | 79.1 | 59.9 | 75.6 | 67.8 |

With the primary encoder, verification improves the explanation. It does not reliably improve the diagnosis, it lowers melanoma sensitivity, and its effect depends on the encoder and the language model. See the paper for intervals and all other settings.

## Contents

| Path | What it holds |
|---|---|
| `protocol_freeze.md` | Dated protocol and log of changes |
| `r3/vision.py`, `r3/scoring.py`, `r3/encoders.py` | Concept scoring, heatmaps, lesion removal |
| `r3/verify.py` | Coverage, reliability, tiers |
| `r3/diagnose.py`, `r3/llm.py`, `r3/audit.py` | Prompts, language model, 256-state audit |
| `r3/present_only.py`, `r3/define_tag.py` | Two added tests (D6 and D2 in the protocol) |
| `r3/analyze_*.py`, `r3/make_*_table*.py` | Analyses and result tables of the paper |
| `r3/make_gguf.py` | Conversion of the full language model weights, used for the 4-bit and 8-bit files |
| `run_r3_queue.sh`, `run_r3_d6.sh` | All language model runs, in order |
| `data/splits/` | Five folds, used for retrieval and calibration only |

## Data and models

PH2 and Derm7pt must be obtained from their providers. BiomedCLIP, MONET, MMed-Llama-3-8B-EnIns and Mistral-7B-Instruct are public. DermLIP is gated and non-commercial, so its weights are not included here. Language models run locally with llama.cpp.

## Setup

```bash
pip install -r requirements.txt
export GROUNDDERM_DATA=/path/to/images   # holds PH2/ and derm7pt/; default: data/images
```

The folder layout that each dataset loader expects is described at the top of `datasets/ph2.py` and `datasets/derm7pt.py`. The language models need `llama-server` from [llama.cpp](https://github.com/ggml-org/llama.cpp). Set the paths of the GGUF files in `MODELS` in `r3/llm.py`, and the path of the DermLIP weights in `r3/encoders.py`. We ran everything on Apple silicon. On other hardware, pass `--device cuda` or `--device cpu` to `r3.vision`.

## Run

```bash
python -m r3.vision   --dataset ph2 --encoder biomedclip   # scores and heatmaps, saved in cache_r3/
python -m r3.diagnose --llm mmed_q3 --set main              # answers, saved in results_r3/
python -m r3.audit    --llm mmed_q3
python -m r3.analyze_diagnosis                              # summaries, saved in analysis_r3/
```

Repeat the first line with `--dataset derm7pt`, and with `--encoder monet` or `dermlip`, for the other settings. Names with R1 or R2 in the code refer to earlier versions of the method, which are kept only as comparison settings.

## Acknowledgement

The five folds follow the splits of the Two-Step baseline by Patrício et al.
