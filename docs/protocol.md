# GroundDerm R3: frozen protocol

Written and committed before any R3 experiment was run. Later changes go in "Deviations" at the end, dated, with the reason. Nothing above that heading is edited after the first commit.

## 0. What was already known when this was written
This protocol is **not** a pre-registration in the strict sense. All R2 results on the same two datasets were known, including:
- PH2 zero-shot: GroundDerm 81.88, Two-Step 80.62, no grounding 82.81, no fallback 83.12 balanced accuracy (BAcc); with full-image Stage 1 and Otsu masks 79.06.
- Derm7pt zero-shot: GroundDerm 66.13, Two-Step 68.13, no grounding 67.15. GroundDerm had lower melanoma sensitivity than both (-13.5 and -17.5 points).
- R2 reliability ranked concept correctness above chance on PH2 and at chance on Derm7pt.
- In R2 the zero-shot prompt had few distinct values (39 for Two-Step on Derm7pt), which motivated E10.
- Published Derm7pt concept AUROC: BiomedCLIP 0.609, MONET 0.689, DermLIP ViT-B/16 0.688 (Derm1M paper).

No result of the aligned method, of any new encoder, attribution method, LLM precision, intervention or referral rule was known.

## 1. Primary method ("aligned")
- Data: PH2 (200 images, 40 melanoma), Derm7pt (1,011 images, 252 melanoma). All images are evaluated. In zero-shot mode nothing is fitted, so results are pooled and folds are not used.
- Encoder: BiomedCLIP, frozen, 224 x 224, resize then centre crop. **Both stages see the full image**, on both datasets.
- Stage 1: s_k = mean over 3 templates of the softmax probability of the concept against its references, temperature 1/exp(4.5944) for BiomedCLIP. Present if s_k >= 0.5.
- Stage 2: GradCAM on the last four block outputs, as in R2, but the target is the **decision logit** d_k = logit(s_k) if present, -logit(s_k) if absent, using all templates and references.
- Stage 3: r_k = coverage(H_k, M) x max(s_k, 1 - s_k). Verified if r_k >= 0.5; partly verified if 0.25 <= r_k < 0.5; unverified if r_k < 0.25. Unverified concepts are reported as inconclusive. **No fallback.** An empty heatmap has coverage 0.
- Masks: expert masks on PH2, Otsu on Derm7pt.
- K = 0. LLM: MMed-Llama-3-8B-EnIns, Q3_K_M, temperature 0, answer constrained to A or B. One call per distinct prompt.
- These settings stay primary whatever the results show.

## 2. Experiments
| ID | Content |
|---|---|
| E1 | Alignment test: Stage 1 frame (crop, full) x Stage 2 target (single-template cosine, contrastive decision logit) x score factor (R2 sigmoid of cosine, decision confidence). Also crop for both stages on PH2. Controls: coverage alone, confidence alone, lesion area fraction alone |
| E2 | Diagnosis: full; no verification; binary tags; fallback restored (3); Two-Step; Otsu masks on PH2; rho in {0.3, 0.4, 0.5, 0.6} with the lower cut at rho/2; the R2 configuration |
| E3 | Mistral-7B-Instruct-v0.3 at Q4_K_M against MMed-Llama-3 at Q4_K_M: full, no verification, Two-Step |
| E4 | MMed-Llama-3 at Q3_K_M, Q4_K_M, Q8_0: full, no verification, Two-Step |
| E5 | Chain of thought: free reasoning up to 512 tokens at temperature 0, then a constrained answer. No text parser. Self-consistency (5 samples, temperature 0.7) on PH2. All replies saved |
| E6 | Encoder swapped for MONET, and for DermLIP ViT-B/16 if access is granted. Same templates, each model's own temperature. Concept AUROC, reliability, diagnosis |
| E7 | Attribution swapped on BiomedCLIP: gScoreCAM (top 300 channels) and occlusion (sliding window) |
| E8 | Expert concept annotations given to the same LLM in the binary format |
| E9 | K = 1 and K = 3 on PH2, K = 1 on Derm7pt, and per-fold calibrated thresholds on PH2, on the aligned pipeline |
| **E10** | **Exhaustive reasoner audit.** All 256 present/absent states of the 8 concepts, for every LLM and precision. (a) agreement between LLMs and precisions over states, unweighted and weighted by how often each state occurs; (b) monotonicity: how often adding a melanoma-related concept lowers P(melanoma), or adding a benign one raises it; (c) replacing one present melanoma-related concept by "inconclusive": change in P(melanoma) |
| **E11** | **Causal lesion-dependence test.** Fill the lesion with the mean colour of the surrounding skin and recompute d_k; separately fill everything outside the lesion. A call is *lesion-dependent* if removing the lesion reverses it. Question: does coverage (and r_k) rank lesion-dependent calls above the others, beyond lesion area and confidence? Second fill (heavy blur) as a sensitivity check |
| **E12** | **Verification as a referral signal.** Refer an image when at least one present melanoma-related concept (atypical network, blue-whitish veil, irregular streaks, irregular dots and globules, regression) is unverified. Compare at the same referral rate with (a) referral by lowest LLM confidence, (b) random referral. Report melanomas missed among retained cases, share of errors captured, referral rate |
| E13 | Reference points without an LLM: a fixed rule (more melanoma-related than benign concepts present), and direct zero-shot BiomedCLIP on the diagnosis |

## 3. Outcomes
Every diagnostic comparison reports differences in **sensitivity, specificity, BAcc and AUROC**, each with a paired stratified bootstrap 95% CI (10,000 resamples). Concept-level analyses use a bootstrap clustered by image.

**Primary comparisons (4 families):**
1. AUROC of r_k for concept correctness on present calls, aligned minus R2 configuration, on Derm7pt (E1).
2. GroundDerm minus Two-Step: sensitivity and specificity, on each dataset (E2).
3. GroundDerm minus no verification: sensitivity and specificity, on each dataset (E2).
4. AUROC of coverage for lesion dependence on present calls, on each dataset (E11).

Families 2 and 3 are tested with exact McNemar by class, Holm-corrected over the 8 tests. Everything else is secondary and reported with intervals only.

**Wording rule.** A difference is called "higher" or "lower" only if its 95% CI excludes 0, otherwise "not resolved". No equivalence margin is used and no result is called equivalent.

## 4. Conclusions fixed in advance
- E1: AUROC interval above 0.5 on Derm7pt means the mismatch contributed to the R2 failure. Otherwise r_k is described only as a spatial measure, not as evidence that a concept is correct.
- E4: if Q8_0 changes the sign of a primary sensitivity or specificity difference whose CI excluded 0, both precisions go in the main table.
- E6 and E8: better concepts and better diagnosis: BiomedCLIP's domain mismatch was a main limit. Better concepts, same diagnosis: concept quality is not the only limit. No better concepts: the limit holds for the encoders tested and no further. No statement about "this family of pipelines".
- E11: if coverage does not beat lesion area alone, say that coverage adds nothing beyond lesion size.
- E12: if verification-based referral does not beat LLM confidence, say so and do not recommend it.
- A better encoder found in E6 is reported as a finding and does not replace the primary model.

## 5. Checks before results are read
- With R2 settings, the new code reproduces the saved R2 scores and tiers.
- With the R2 prompts, the new LLM server reproduces the saved R2 decisions; agreement is reported.
- Q3_K_M built from the full weights is compared with the published Q3_K_M file, to validate the conversion.

## Deviations
**D1 (30 Dec 2026, added after some results were known).** The causal test (E11), planned for BiomedCLIP only, is also run for MONET and DermLIP, and the three encoders are shown side by side in one main table.
- Known when this was decided: E1 and E11 for BiomedCLIP, the PH2 diagnosis results for BiomedCLIP, and for MONET the concept AUROC and the AUROC of r_k on both datasets.
- Not known: any E11 result for MONET, any diagnosis with MONET, any DermLIP result beyond a 16-image loading check.
- The analysis is the frozen E11 code, unchanged. All of it is secondary. BiomedCLIP stays the primary encoder, no encoder is selected by its results, and every encoder is reported.

**D2 (30 Dec 2026, added after some results were known, logged before it is run).** Test of a defined tag. The frozen prompt uses the tag "INCONCLUSIVE" and never explains it. One fixed text is added to the end of the system message of every graduated prompt; nothing else changes:
> ### Tag Definition
>
> INCONCLUSIVE means that the finding could not be confirmed. It does not mean that the finding is absent.
- Known when this was decided: all mmed_q3 results of E1, E2, E7 (concept part), E8, E10, E11, E12 and E13 for BiomedCLIP, including that verification lowers melanoma sensitivity and that a withdrawal acts almost like an absent finding. Results for mmed_q8 and part of mistral_q4 existed as files but had not been read.
- Not known: any reply to a prompt with the definition.
- Model: mmed_q3 only. One wording, written before any reply was seen. No other wording will be tried, whatever the result.
- Runs: (a) the 256-state audit with the definition (graduated, and each withdrawal of one present melanoma-related concept); (b) GroundDerm and no verification with the definition, on both datasets.
- Main question: melanoma sensitivity of GroundDerm with the definition minus without it, on Derm7pt. Also reported: specificity, BAcc and AUROC, both datasets, and the change in no verification, which contains no withdrawn finding and so shows the effect of the added text alone. In the audit: mean change and number of melanoma answers turned to nevus, for withdrawn and for absent, with the definition.
- Conclusions fixed in advance: (1) sensitivity interval above 0 and BAcc interval not below 0: the missing definition explains part of the loss, and defining the tag is recommended; if specificity falls by an interval that excludes 0, the change is described as a shift between the two error types and not as an improvement unless BAcc or AUROC is also higher. (2) Sensitivity interval includes 0: "not resolved", and the definition is not presented as a remedy. (3) Sensitivity interval below 0: say so.
- Secondary, outside the Holm family, intervals only. The primary method and prompt do not change.

**D3 (31 Dec 2026, added after all other results were known, logged before it is computed).** Averaging over a withdrawn finding. The results show that the tag "INCONCLUSIVE" is not read as unknown. D3 tests a way to treat it as unknown by construction, without any new model reply.
- Rule: for each image, the withdrawn concepts are those with r_k < 0.25, as in GroundDerm. The remaining calls stay as they are. P(melanoma) is the mean of the saved P(melanoma) of the same language model over all 2^u completions of the u withdrawn concepts, each completion written with the no-verification prompt (E10 audit table). Each withdrawn concept is present or absent with weight 0.5. The answer is melanoma if the mean exceeds 0.5. Nothing is fitted.
- Variant, reported beside it whatever it shows: the weight of "present" is s_k instead of 0.5. No other weight or threshold will be tried.
- Settings: all six (BiomedCLIP with mmed_q3, mmed_q4, mmed_q8, mistral_q4; MONET and DermLIP with mmed_q3), both datasets.
- Known when this was decided: every result of E1 to E13, D1 and D2. This is therefore an exploratory, post-hoc proposal. Not known: any result of the averaging.
- Comparisons: averaging minus GroundDerm, and averaging minus no verification, in sensitivity, specificity, BAcc and AUROC, intervals only, outside the Holm family.
- Conclusions fixed in advance: (1) it is called a remedy only if, against GroundDerm, resolved gains outnumber resolved losses over the 12 setting-by-dataset pairs in both BAcc and AUROC, and against no verification no pair has a resolved loss in BAcc. (2) If it only meets the first part, it is described as better than the tag but not better than leaving verification out. (3) Otherwise it is reported as not a remedy. In every case all 12 pairs are reported, and it does not become the primary method.

**D4 (31 Dec 2026, added after all other results were known, logged before it is computed).** Direct diagnosis with the dermatology encoders. E13 reports direct zero-shot diagnosis for BiomedCLIP only. The same reference point is added for MONET and DermLIP, from the diagnosis scores saved with the image features (`dx_full`, same two prompts, melanoma if its score is higher).
- Known when this was decided: every result of E1 to E13 and D1 to D3, and that another paper (TRACE-Mel, arXiv 2612.11371) reports a high AUROC for zero-shot MONET on PH2 with its own prompts. Not known: any value of our own for these two encoders.
- Comparison: GroundDerm with an encoder minus direct diagnosis with the same encoder, in sensitivity, specificity, BAcc and AUROC, both datasets, intervals only, outside the Holm family. No prompt or threshold is changed.
- Reading fixed in advance: if direct diagnosis has a resolved advantage in BAcc or AUROC for any encoder and dataset, the paper says that the concept route costs accuracy there. If nothing is resolved, it says so. All four new comparisons are reported.

**D5 (31 Dec 2026, logged after it was computed).** Precision of the explanation before and after verification. The precision of present calls per tier (E1) was already reported. D5 combines the same counts into the precision of all present calls before verification and of those that remain after it, for the three encoders, and compares this with withdrawing the same number of calls by lowest lesion area or lowest confidence (`r3/analyze_explanation.py`).
- Known when this was decided: every result of E1 to E13 and D1 to D4. A first version was computed before this entry was written. It is therefore exploratory, and the paper labels it so.
- All six encoder-by-dataset pairs are computed, with and without regular streaks. The threshold is the frozen one (r_k < 0.25).

**D6 (31 Dec 2026, logged before any reply is obtained).** Verification of present calls only. E1 shows that r_k carries no information about absent calls, and the exploratory analysis of E4 shows that withdrawn absences cause many of the false alarms. In D6, absent calls keep the tag that they have without verification, and present calls are tagged as in GroundDerm (`r3/present_only.py`).
- Known when this was decided: every result of E1 to E13 and D1 to D5. Some of the prompts already have a saved answer because they also occur in other conditions. No D6 result has been computed.
- Settings: all six (BiomedCLIP with mmed_q3, mmed_q4, mmed_q8, mistral_q4; MONET and DermLIP with mmed_q3), both datasets. No other variant and no threshold will be tried.
- Comparisons: D6 minus GroundDerm, minus no verification and minus Two-Step, in sensitivity, specificity, BAcc and AUROC, intervals only, outside the Holm family.
- Conclusions fixed in advance: (1) it is called an improvement over GroundDerm only if resolved gains in BAcc outnumber resolved losses over the 12 pairs and no pair has a resolved loss in AUROC. (2) It is called better than leaving verification out only if the same holds against no verification. (3) Otherwise it is reported as not a remedy. All 12 pairs are reported, and it does not become the primary method.

**D7 (31 Dec 2026, logged after it was computed).** Two checks of statements in the paper (`r3/analyze_checks.py`, no model is called). Both are exploratory.
- Absent calls alone: AUROC of r_k for a correct call. E1 reported present calls, and present and absent calls together, but not absent calls alone. With BiomedCLIP it is at chance on both datasets. The statement in D6 that r_k carries no information about absent calls rested on the pooled value; this check supports it for BiomedCLIP. With MONET on PH2 the AUROC is below chance.
- Reference for "unknown" in the audit (E10c): the mean of P(melanoma) with the finding present and with it absent. The equal weights are our choice. A withdrawal is compared with this reference and with an absent finding, for all audited models and for the prompt of D2.

**D8 (1 Jan 2027, logged before any result is known).** The medical language model at 16 bits. E4 tested 3, 4 and 8 bits, and [the peer review] asked for a higher-precision baseline to rule out quantisation effects.
- Known when this was decided: every result of E1 to E13 and D1 to D7. Not known: any answer at 16 bits. One prompt was sent twice before this entry to measure the run time, and its answer was not looked at.
- Model: `mmed_f16`, the F16 file from which the Q4_K_M and Q8_0 files were made. It does not fit on the GPU, so some or all layers run on the CPU. As a control for this, 40 prompts are answered again at Q8_0 with the same setting and compared with the saved Q8_0 answers.
- Conditions: GroundDerm, no verification and Two-Step with BiomedCLIP, both datasets, with the unchanged E4 prompts and code. No other variant will be tried.
- Comparisons: GroundDerm minus Two-Step and minus no verification, in sensitivity, specificity, BAcc and AUROC, with the intervals of E4, outside the Holm family. Also reported: agreement of the answers at 16 bits with those at 3, 4 and 8 bits.
- Reading fixed in advance, for Derm7pt: (1) sensitivity lower and specificity higher than without verification, both intervals excluding 0: the shift is not caused by quantisation, and its size at 16 bits is reported. (2) One or both intervals include 0: the shift is "not resolved" at 16 bits, and the paper says that it may depend on quantisation. (3) Opposite sign with an interval that excludes 0: the paper says that the direction depends on precision, also in the Abstract. The comparison with Two-Step is read in the same way. PH2 is reported whatever it shows.
- Q3_K_M stays the primary setting.

**D8, note on the run method (1 Jan 2027, 16:00; written while the run was in progress, before any 16-bit answer was looked at and before any result was computed).** The 16-bit model does not fit in the memory of the computer, so the unchanged E4 code, which makes one pass over the weights for every output token, would have needed more than a day. The run therefore uses `r3/run_wide.py`, `r3/wide.py`, `r3/verify_draft.cpp` and `r3/answer.gbnf`. The prompts, the greedy choice and the answer format are those of E4. The tokens that the 8-bit model wrote before the answer letter are used as a draft, the 16-bit model is run once over the prompt and the draft, and wherever its own most likely allowed token differs from the draft, the draft is corrected and the prompt is run again. There are 672 distinct prompts. Checks at Q8_0 against the saved answers: on the GPU, 20 of 20 answers and token paths equal, largest difference in the melanoma probability 0.0014; the planned control on the CPU, 40 of 40 answers equal, 32 of 40 token paths equal, largest difference 0.0748, mean 0.0111. The comparisons and their reading stay as fixed above.
