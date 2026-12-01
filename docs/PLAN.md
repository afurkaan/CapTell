# CapTell: plan

**Task.** Given an image and a caption, decide: written by a **human** or by a **VLM**?
**Claim to test.** Text-only detectors struggle on short captions; also looking at the image helps.

## 1. Why this is new

- I found no benchmark that pairs human and VLM captions *of the same images* for detection.
- The closest work, a 2022 "Turing test" for captions, used old captioners and text-only classifiers.
- Captions are short (about 10 words), which is the hardest setting for text-only detectors.
- The image *is* the prompt, so regenerating a caption is exact. MAGRET has to guess its prompt.

## 2. Dataset (built locally, no API cost)

| | Source | Size |
|---|---|---|
| Images | COCO val2017 (random subset) | 3,000 images |
| Human captions | COCO (5 per image) | 3 per image → 9,000 |
| AI captions | 3 small open VLMs, 1 caption each | 3 per image → 9,000 |

- **Generators:** Florence-2-large (0.8B), SmolVLM2 (2.2B), Qwen-VL (2–3B). Florence-2 was trained on COCO-style captions, so it is the natural hard case.
- **Prompts, two tiers:**
  - *Plain:* "Describe this image in one sentence."
  - *Style-matched:* two example human COCO captions of *other* images, then "write a caption like these".
- **Split by image:** 70 / 10 / 20, so the same image never appears in both train and test.
- **Normalization:** lowercase, collapse whitespace, strip the final period. Without it, a detector can win on formatting alone, since COCO captions are messy and VLM captions are clean.

## 3. Detector: three image-aware signals

A fixed **scorer VLM** computes the features. A small classifier (logistic regression / gradient boosting) combines them.

| Signal | What it measures | Intuition |
|---|---|---|
| **S1 Re-caption similarity** | The scorer captions the image k times. Compare the input caption to those captions (ROUGE-L, BLEU, Jaccard, embedding cosine). | VLM captions look like other VLM captions. |
| **S2 Image-conditioned surprise** | The caption's log-likelihood under the scorer *with* the image vs *without* it, and the difference between the two. | Machine captions are more predictable given the image. Humans add unexpected details. |
| **S3 CLIP alignment** | CLIP / SigLIP image–text score. | VLM captions are generic and evenly aligned; humans are selective and add opinions. |

## 4. What we compare

| Group | Methods |
|---|---|
| Trivial | length only, majority class |
| Text-only | TF-IDF + LR, fine-tuned RoBERTa, LM perplexity, **SGG-ATD** (+ M-RangeDetector / MAGRET from teammates) |
| Image-aware (ours) | S1, S2, S3, each alone and fused |
| Full fusion | text-only + image-aware |

## 5. Experiments

1. **In-distribution:** all generators in train and test.
2. **Unseen generator:** train on 2 VLMs, test on the 3rd.
3. **Ablation:** which signal helps; text-only vs +image.
4. **Prompt tier:** plain vs style-matched (does detection survive style imitation?).
5. **Scorer = generator vs scorer ≠ generator:** how much depends on knowing the generator.

Metrics: F1 (AI = positive), AUROC, and TPR at 1% FPR.

## 6. App (deliverable)

Gradio demo: upload an image and a caption. It shows the human/AI probability and a bar for each signal, plus the scorer's own captions.

## 7. Timeline (about 2 weeks)

| Days | Work |
|---|---|
| 1–2 | Download COCO subset; generation script; generate the plain tier |
| 3–4 | Style-matched tier; normalization; length / TF-IDF sanity checks |
| 5–7 | Signals S1–S3; feature caching |
| 8–9 | Classifiers, baselines on captions, experiments 1–5 |
| 10–11 | Gradio app |
| 12–14 | Report tables / figures; buffer |

## 8. Risks and decisions

| Risk | Plan |
|---|---|
| Text-only already near 100% (formatting / length cues) | Normalization + style-matched tier. If it is still trivial, that is itself a finding, and we report it. |
| M1 Mac is slow (about 2–5 s per caption for a 2–3B VLM) | 3,000 images; long runs overnight. Optional: Colab GPU for generation. |
| Scorer is also a generator, which makes S1 artificially easy | Report it as experiment 5; use a held-out generator for the main result. |
| Short COCO captions limit signals | Optional extension: long descriptions (Localized Narratives / DOCCI). |
