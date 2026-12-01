# CapTell: Image-Grounded Detection of Machine-Generated Captions

NLP course project, binary machine-generated text (MGT) detection.
Repo: https://github.com/afurkaan/CapTell

## 1. Problem

Given an **image** and a **caption**, decide whether the caption was written by a **human** or by a
**vision-language model (VLM)**.

**Hypothesis.** Text-only detectors work poorly on short texts. Captions are about 10 words long. Our
detector also looks at the image, and the image gives it extra evidence.

## 2. Why it is new

- We found no benchmark that pairs human and VLM captions **of the same images** for detection.
- The closest prior work is a 2022 caption "Turing test". It used old captioners and text-only classifiers.
- For a caption, the image *is* the prompt, so we can regenerate captions exactly. Text detectors like
  MAGRET have to guess the prompt.
- Short texts are the hardest setting for text-only detectors, so this is a fair stress test for them.

## 3. Project parts

| Part | What | Owner | Status |
|---|---|---|---|
| Baseline 1 | SGG-ATD (Gupta & Li, IJCNLP-AACL Findings 2025) | Furkan | done |
| Baseline 2 | M-RangeDetector (ACL Findings 2025) | teammate | in progress |
| Baseline 3 | MAGRET (COLING 2025) | teammate | in progress |
| Contribution | CapTell detector + dataset | team | in progress |
| App | Gradio demo | team | planned |
| Report | paper-style report | team | planned |

The baselines are run (1) on their original data, to check our re-implementation against the paper,
and (2) on our caption dataset, as text-only competitors.

## 4. Dataset

| | Source | Size |
|---|---|---|
| Images | COCO val2017 | 5,000 |
| Human captions | COCO (about 5 per image) | 25,014 |
| AI captions | 3 generator VLMs × 2 prompt tiers (Florence-2: plain only) | 5 sets × 5,000 |
| Extra AI set | scorer VLM's own captions (experiment 5 only) | 2 sets × 5,000 |

**Generators (small open VLMs):**

| Model | Size | Note |
|---|---|---|
| Florence-2-large | 0.8B | Trained on COCO-style captions, so the hardest case. Plain tier only (no free-text prompt). |
| SmolVLM2-2.2B-Instruct | 2.2B | Imitates human style well. |
| Qwen3-VL-2B-Instruct | 2B | Long, detailed captions; mostly ignores style examples. |
| InternVL3-2B | 2B | The **scorer** (Section 5). Its captions are used only in experiment 5. |

**Prompt tiers:**
- **Plain:** "Describe this image in one sentence."
- **Style-matched:** two human COCO captions of *other* images are shown as examples, then
  "Write one caption for this image in the same style."

**Settings:**
- Decoding is greedy, with at most 48 new tokens.
- **Split by image** 70 / 10 / 20, so one image never appears in both train and test.
- **Normalization:** lowercase, collapse whitespace, strip the final period. COCO captions are messy
  and VLM captions are clean, so without this a detector could win on formatting alone.

**Example (image 285, a bear):**

| Source | Caption |
|---|---|
| Human (COCO) | "A big burly grizzly bear is show with grass in the background." |
| SmolVLM2 plain | "A brown bear with a black nose is sitting on the grass." |
| SmolVLM2 style | "a brown bear in a grassy field" |
| Qwen3-VL plain | "A close-up of a large, brown bear with a gentle expression, standing in a field of green grass." |

## 5. Method: three image-aware signals

A fixed **scorer VLM** (InternVL3-2B) computes the features. A small classifier (logistic regression /
gradient boosting) combines them.

| Signal | What it computes | Intuition |
|---|---|---|
| **S1 Re-caption similarity** | The scorer captions the image k times. The input caption is compared to these (ROUGE-L, BLEU, Jaccard, embedding cosine). | VLM captions resemble other VLM captions. |
| **S2 Image-conditioned surprise** | Caption log-likelihood under the scorer **with** the image, **without** it, and the difference. | Machine captions are more predictable given the image; humans add unexpected details. |
| **S3 CLIP alignment** | CLIP / SigLIP image-text similarity. | VLM captions are generic and evenly aligned; humans are selective. |

## 6. Comparisons

| Group | Methods |
|---|---|
| Trivial | length only, majority class |
| Text-only | TF-IDF + LR, fine-tuned RoBERTa, LM perplexity, SGG-ATD, M-RangeDetector, MAGRET |
| Image-aware (ours) | S1, S2, S3, each alone and fused |
| Full fusion | text-only + image-aware features |

## 7. Experiments

1. **In-distribution:** all generators in train and test.
2. **Unseen generator:** train on 2 VLMs, test on the 3rd.
3. **Ablation:** contribution of each signal; text-only vs +image.
4. **Prompt tier:** plain vs style-matched. Does detection survive style imitation?
5. **Scorer = generator vs scorer ≠ generator:** how much the detector depends on knowing the generator.

**Metrics:** F1 (AI = positive class), AUROC, TPR at 1% FPR.

## 8. App

A Gradio demo. The user uploads an image and a caption. The app shows:
- the human / AI probability;
- one bar per signal;
- the scorer's own captions of the image.

## 9. Progress log

| Date | Done |
|---|---|
| Nov 2026 | **SGG-ATD re-implemented** (`baselines/sgg-atd`). F1 on RAIDAR data: News 0.58 / CW 0.62 / Essay 0.82 (paper: 0.79 / 0.72 / 0.88). Essay and the ablations reproduce. The News / CW gap was investigated; it comes from the data, not a bug (details in its README). |
| Nov 2026 | Repo organized: `baselines/`, `captell/`, `docs/`. Plan written (`docs/PLAN.md`). |
| Nov 2026 | **Caption generation code** (`captell/src/generate.py`). Supports all 4 VLMs and both tiers, and it is resumable. Tested on 8 images per model. |
| Nov 2026 | Generation is too slow on a laptop (M1: 3–27 s per caption, about 165 h for all sets), so it moved to **Colab** (`captell/notebooks/generate_colab.ipynb`). |
| Dec 2026 | Full caption generation running on Colab. |

## 10. Next steps

| # | Step | Output |
|---|---|---|
| 1 | Finish generation; normalize; length / TF-IDF sanity checks | dataset + "how easy is text-only?" numbers |
| 2 | Signals S1–S3 with the scorer (GPU) | cached feature files |
| 3 | Classifiers + all baselines on captions | results tables |
| 4 | Experiments 1–5 | report tables / figures |
| 5 | Gradio app | demo |
| 6 | Report | final paper |

## 11. Risks

| Risk | Plan |
|---|---|
| Text-only detection is already near 100% (length / style cues) | Normalization + style-matched tier. If it is still trivial, we report that as a finding. |
| The scorer is also a generator, so S1 becomes artificially easy | The main results use held-out generators; the scorer = generator case is reported separately (exp. 5). |
| Short captions limit what the signals can find | Optional extension: long descriptions (Localized Narratives / DOCCI). |
| GPU time | Colab, or teammates' servers. All scripts resume after interruption. |

## 12. Where things are

```
baselines/sgg-atd/      SGG-ATD code, results, README (results vs paper)
baselines/<name>/       teammates' baselines (same layout: README, requirements.txt, src/, results/)
captell/src/            CapTell code (generate.py; signals / classifiers coming)
captell/notebooks/      Colab notebooks
docs/PLAN.md            short plan
docs/PROJECT.md         this file
```
