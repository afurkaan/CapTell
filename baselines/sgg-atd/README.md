# SGG-ATD re-implementation (baseline)

Re-implementation of **"Seeing Through the Mask: AI-Generated Text Detection with
Similarity-Guided Graph Reasoning"** (Gupta & Li, Findings of IJCNLP 2025).
No official code exists; everything here follows the paper text, and every choice the
paper does not specify is listed below.

## Setup

All commands are run from this folder (`baselines/sgg-atd`). A local virtual environment is used, so the
base/conda Python is never touched.

```bash
cd baselines/sgg-atd
```

```bash
uv venv .venv --python 3.11
```

```bash
uv pip install --python .venv/bin/python -r requirements.txt
```

## Pipeline

```bash
.venv/bin/python src/download_data.py                 # RAIDAR News / CW / Essay -> data/*.jsonl
```

```bash
.venv/bin/python src/preprocess.py --domains news cw essay   # POS keywords, 30% masking, ALBERT predictions -> cache/
```

```bash
mkdir -p models && curl -L -o models/cc.en.300.bin.gz https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.en.300.bin.gz && gunzip models/cc.en.300.bin.gz
```

```bash
.venv/bin/python src/embed.py                         # FastText vectors for all keywords -> cache/fasttext_vocab.npz
```

```bash
.venv/bin/python src/train.py --domains news          # graph + GCN, 3 seeds, prints mean±std
```

Ablations / other settings (see the docstring of `src/train.py`):
`--edges cos|dot`, `--model mlp`, `--no_pred`, `--mask_ratio`, `--lm`,
`--train_domains cw essay --test_domains news` (OOD). All runs are appended to `results/results.jsonl`.

Full experiment scripts: `bash scripts/ablations.sh essay` (Table 2 + Table 5 for one domain) and
`bash scripts/ood.sh` (Table 4).

Labelled variants used to investigate the News/CW gap (none is the default):

| Flag | Meaning |
|---|---|
| `preprocess.py --mask_base tok` + `train.py --cache_suffix _T` | number of masks = ⌊0.3·(all words)⌋ (Eq. 1 read literally; reproduces the 9 masks of the Fig. 2 example), positions still chosen among keywords |
| `preprocess.py --cased` + `train.py --cache_suffix _C` | keep original keyword case (Fig. 2 shows cased keywords; FastText is cased) |
| `train.py --balance` | subsample human texts to the AI count (Table 1 lists only AI counts) |

| Folder | Content |
|---|---|
| `src/` | code |
| `data/` | datasets (`raw/` = original RAIDAR files) |
| `cache/` | ALBERT predictions and FastText lookup table |
| `models/` | FastText `cc.en.300.bin` (7 GB) |

`data/`, `cache/`, `models/`, `nltk_data/` and `logs/` are not in git; the pipeline above recreates them.
| `results/` | all experiment results (`results.jsonl`, one line per run) |
| `scripts/` | experiment sweeps |

## Data

The paper takes News, Creative Writing and Student Essay "from Verma et al. (2023)".
The sizes in its Table 1 (479 / 728 / 13,629, median length 45 / 38 / 82) are exactly the
**GPT-generated half** of the RAIDAR versions of these datasets
([cvlab-columbia/RaidarLLMDetect](https://github.com/cvlab-columbia/RaidarLLMDetect)), so we use
those files. The text to classify is the `input` field; the other fields are RAIDAR's GPT rewrites
and are not used.

| Domain | AI | Human | Total |
|---|---|---|---|
| News | 479 | 730 | 1,209 |
| Creative Writing | 728 | 973 | 1,701 |
| Student Essay | 13,629 | 22,172 | 35,801 |

The 4th dataset (Vulnerability / NVD) was built by the authors and is not public.

## Implementation decisions

Taken from the paper:

| Paper | Implementation |
|---|---|
| keywords = nouns + verbs via NLTK POS tagging (3.1) | `nltk.pos_tag`, tags `NN*` and `VB*`, alphabetic tokens only |
| mask 30% of keywords (Eq. 1) | `floor(0.3·|K|)` randomly chosen keyword occurrences replaced by `[MASK]` |
| ALBERT-base-v2 predicts masked keywords (Eq. 2) | HuggingFace `albert-base-v2`, top-1 per mask |
| filter punctuation / malformed outputs | top-1 restricted to whole-word, alphabetic vocabulary pieces |
| nodes = original + predicted keywords, FastText features | `cc.en.300.bin` (sub-word model, so OOV words get vectors) |
| A = cosine (Eq. 3), S = dot product (Eq. 4), A' = A + S (Eq. 5) | exactly as written, fully connected graph |
| 2-layer GCN, `D^-1/2 (A'+I) D^-1/2 Z W`, ReLU (Eq. 6) | dense GCN in plain PyTorch |
| mean pooling + classifier + softmax (Eq. 7) | mean over nodes → Linear(hidden, 2) |
| binary cross-entropy (Eq. 8) | 2-class cross-entropy (equivalent for a 2-way softmax) |
| Adam, lr 0.01, 100 epochs (4.2) | same |
| random 80/20 split (4.1), F1 | stratified 80/20; F1 with AI = positive class; final-epoch model |

Not specified in the paper, our choice:

| Item | Choice | Reason |
|---|---|---|
| negative edge weights | A' clipped at 0 | dot products can be negative, giving degree ≤ 0 and undefined `D^-1/2` |
| texts with < 4 keywords (`floor` gives 0 masks) | mask at least 1 keyword (`--min_one_mask 1`) | otherwise short texts get no predicted nodes |
| lowercasing | keywords and predictions lowercased | so a correct prediction gives the same node word |
| duplicate words | kept (one node per occurrence) | the paper does not mention de-duplication |
| hidden size / dropout / batch size | 128 / 0.5 / 32 | common GCN defaults |
| random masking at test time | fixed seed per text | deterministic, reproducible evaluation |
| seeds | 3 seeds (0, 1, 2), mean ± std | the paper reports a single run |
| additional metrics | macro-F1, accuracy, AUROC | F1 alone depends on class balance |
| batching | length-bucketed batches (`--bucket 1`) | speed only (3× faster on Essay); same model and loss |

## Results

In-domain, stratified 80/20 split, final epoch, mean ± std over 3 seeds. F1 has AI as the positive class; the paper reports a single run.

| Setting | News | CW | Essay |
|---|---|---|---|
| **SGG-ATD (ours)** | 0.575 ± 0.044 | 0.617 ± 0.006 | **0.819 ± 0.004** |
| SGG-ATD (paper, Table 2) | 0.79 | 0.72 | 0.88 |
| RAIDAR (paper, Table 2) | 0.63 | 0.65 | 0.69 |
| AUROC (ours) | 0.697 | 0.690 | 0.930 |

Ablations (ours vs paper Table 5):

| Ablation | News ours / paper | CW ours / paper | Essay ours / paper |
|---|---|---|---|
| full model | 0.575 / 0.79 | 0.617 / 0.72 | 0.819 / 0.88 |
| cosine edges only | 0.589 / 0.76 | 0.605 / 0.69 | 0.830 / 0.84 |
| contextual (dot) edges only | 0.570 / 0.75 | 0.611 / 0.67 | 0.818 / 0.83 |
| GCN replaced with MLP | 0.535 / 0.69 | 0.604 / 0.63 | 0.812 / 0.80 |
| no predicted-keyword nodes (extra) | 0.592 / – | 0.613 / – | 0.828 / – |

What the ablations show:
- **Agrees with the paper:** GCN beats MLP on all three datasets (largest gap on News), and the two edge types are close, with cosine slightly better.
- **Differs from the paper:**
  - Combining both edge types (A + S) does not beat cosine alone.
  - Removing the ALBERT-predicted nodes does not hurt. The paper's main claim rests on these nodes, and we cannot confirm their contribution.

Out-of-distribution (leave-one-domain-out, paper Table 4). The Vulnerability set is not public, so we train
on the 2 remaining domains instead of 3 (`scripts/ood.sh`):

| Test domain (train on the other two) | Ours F1 | Ours AUROC | Paper F1 |
|---|---|---|---|
| News | 0.306 ± 0.014 | 0.439 | 0.67 |
| CW | 0.121 ± 0.025 | 0.505 | 0.65 |
| Essay | 0.417 ± 0.011 | 0.457 | 0.61 |

Out of domain, the detector does not transfer at all: AUROC is at or below chance. Per-domain statistics
from our cache explain why:

| Domain | median #keywords AI / human | AUROC of length alone | ALBERT top-1 reconstruction acc. AI / human |
|---|---|---|---|
| News | 22 / 20 | 0.58 | 0.260 / 0.260 |
| CW | 16 / 9 | 0.64 | 0.264 / 0.215 |
| Essay | 39 / 44 | 0.44 | 0.331 / 0.189 |

* **Length cues flip direction across domains.** In News and CW the AI texts are longer; in Essay they are
  shorter. A model trained with Essay in the mix learns cues that are inverted on the other domains, which
  gives AUROC below 0.5.
* **The paper's core hypothesis holds only on Essay.** The hypothesis is that the LM reconstructs AI
  keywords better. On Essay the reconstruction gap is large (0.33 vs 0.19), and that is where we come close
  to the paper. On News there is no gap at all (0.26 vs 0.26), and on CW it is small. This is the most
  likely reason for the News/CW gap below.

## Investigating the News / CW gap

On Essay we are close to the paper (F1 0.82 vs 0.88). On News and CW we are clearly below
(about 0.58 / 0.62 vs 0.79 / 0.72). Each paper-grounded alternative below was run as its own labelled
experiment (3 seeds, F1 with AI = positive class):

| Variant | News | CW |
|---|---|---|
| default (30% of keywords, lowercase, imbalanced, final epoch) | 0.575 | 0.617 |
| masks = ⌊0.3·\|T\|⌋ over all words (Eq. 1 / Fig. 2) | 0.570 | 0.609 |
| cased keywords | 0.580 | 0.587 |
| balanced classes | 0.604 | 0.660 |
| best epoch picked on the test set (optimistic, diagnostic only) | 0.645 | 0.647 |
| paper, SGG-ATD | 0.79 | 0.72 |
| paper, RAIDAR baseline (Table 2) | 0.63 | 0.65 |

None of these closes the gap; AUROC stays around 0.70 in every variant, so the signal itself is weak on
these two small datasets (about 1k texts, median 40 words). Two further observations:

* With many masks in one short text, ALBERT-base-v2 collapses to one token (for example "them" for every
  mask). We checked that this is the model's real behaviour: transformers 4.44 gives identical outputs.
* Our News/CW numbers are close to the RAIDAR numbers the paper itself reports on the same data.
