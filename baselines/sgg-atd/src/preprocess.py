"""SGG-ATD steps 1-2 (paper Sec. 3.1-3.2): keyword extraction, masking, masked keyword prediction.

For every text:
  1. tokenize + POS-tag (NLTK); keywords K = nouns (NN*) and verbs (VB*)          [Sec 3.1]
  2. randomly choose floor(alpha * |K|) keywords (alpha = 0.3) and replace each
     with the ALBERT mask token                                                   [Eq. 1]
  3. ALBERT-base-v2 predicts every masked position; punctuation / malformed
     sub-word outputs are filtered (we take the highest-ranked valid word)        [Eq. 2]

Output (cache/<domain>_<lm>_m<ratio>.jsonl), one line per text:
  {"label", "keywords": [...], "masked_idx": [...], "masked": [...], "predicted": [...]}
"""
import argparse
import json
import os
import random
import re

import nltk
import torch
from tqdm import tqdm
from transformers import AutoModelForMaskedLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
NLTK_DIR = os.path.join(ROOT, "nltk_data")
nltk.data.path.insert(0, NLTK_DIR)

TOKEN_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+(?:[.,]\d+)*|[^\w\s]")
WORD_RE = re.compile(r"^[A-Za-z]+$")


def ensure_nltk():
    for res, path in [("averaged_perceptron_tagger_eng", "taggers/averaged_perceptron_tagger_eng")]:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(res, download_dir=NLTK_DIR, quiet=True)


def extract(text):
    """Return token spans and indices of keyword tokens (nouns + verbs)."""
    spans = [(m.start(), m.end(), m.group()) for m in TOKEN_RE.finditer(text)]
    tags = nltk.pos_tag([s[2] for s in spans]) if spans else []
    kw_idx = [i for i, (tok, tag) in enumerate(tags)
              if (tag.startswith("NN") or tag.startswith("VB")) and WORD_RE.match(tok)]
    return spans, kw_idx


def build_masked(text, spans, mask_tok_idx, mask_token):
    out, last = [], 0
    for i in sorted(mask_tok_idx):
        s, e, _ = spans[i]
        out.append(text[last:s])
        out.append(mask_token)
        last = e
    out.append(text[last:])
    return "".join(out)


class Predictor:
    def __init__(self, name, device, topk=50):
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForMaskedLM.from_pretrained(name).to(device).eval()
        # MLM head name differs per architecture (ALBERT: predictions, BERT/DeBERTa: cls, RoBERTa: lm_head)
        self.head = next(getattr(self.model, a) for a in ("predictions", "cls", "lm_head") if hasattr(self.model, a))
        self.device = device
        self.topk = topk
        # valid = a whole word (word-start marker) made only of letters, len >= 2 or "a"/"i"
        vocab = self.tok.convert_ids_to_tokens(list(range(len(self.tok))))
        self.wordpiece = any(t.startswith("##") for t in vocab[:5000] + vocab[-5000:])
        self.valid = torch.zeros(len(vocab), dtype=torch.bool)
        self.words = []
        for i, t in enumerate(vocab):
            w = self._clean(t)
            self.words.append(w)
            if w is not None and i not in self.tok.all_special_ids:
                self.valid[i] = True
        self.valid = self.valid.to(device)

    def _clean(self, t):
        # SentencePiece (ALBERT/DeBERTa) uses "▁", RoBERTa BPE uses "Ġ" for word starts;
        # BERT WordPiece marks continuation pieces with "##" (anything else is a word start).
        if self.wordpiece and not t.startswith("##") and not t.startswith("["):
            w = t
        elif t.startswith("▁") or t.startswith("Ġ"):
            w = t[1:]
        else:
            return None
        if WORD_RE.match(w) and (len(w) >= 2 or w.lower() in ("a", "i")):
            return w.lower()
        return None

    @torch.no_grad()
    def predict(self, masked_texts, n_masks):
        enc = self.tok(masked_texts, return_tensors="pt", padding=True, truncation=True,
                       max_length=512).to(self.device)
        # Run the encoder, then apply the MLM head ONLY at masked positions. Computing full-vocabulary
        # logits for every token (batch x 512 x 30k) costs several GB per batch on long texts.
        hidden = self.model.base_model(**enc).last_hidden_state
        is_mask = enc["input_ids"] == self.tok.mask_token_id
        top_all = []
        if is_mask.any():
            lg = self.head(hidden[is_mask]).masked_fill(~self.valid, float("-inf"))
            top_all = lg.argmax(-1).tolist()
        counts = is_mask.sum(1).tolist()
        preds, k = [], 0
        for b in range(len(masked_texts)):
            row = [self.words[t] for t in top_all[k:k + counts[b]]]
            k += counts[b]
            # masks lost to truncation (very long texts) -> no prediction
            row += [None] * (n_masks[b] - len(row))
            preds.append(row)
        return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domains", nargs="+", default=["news", "cw", "essay"])
    ap.add_argument("--mask_ratio", type=float, default=0.3)
    ap.add_argument("--min_one_mask", type=int, default=1,
                    help="mask at least one keyword when floor(alpha*|K|)=0 (short texts)")
    ap.add_argument("--mask_base", choices=["kw", "tok"], default="kw",
                    help="kw: |M| = floor(a*|K|) (30%% of keywords); tok: |M| = floor(a*|T|) with T = all word "
                         "tokens (Eq. 1 literally, matches the Fig. 2 example), positions still chosen among keywords")
    ap.add_argument("--cased", action="store_true",
                    help="keep the original case of keywords (as in the paper's Fig. 2; FastText is cased). "
                         "ALBERT-base-v2 is uncased, so predictions stay lowercase")
    ap.add_argument("--lm", default="albert-base-v2")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    ensure_nltk()
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    pred = Predictor(args.lm, device)
    os.makedirs(os.path.join(ROOT, "cache"), exist_ok=True)
    lm_tag = args.lm.split("/")[-1]

    for domain in args.domains:
        rows = [json.loads(l) for l in open(os.path.join(ROOT, "data", f"{domain}.jsonl"), encoding="utf-8")]
        suffix = ("" if args.mask_base == "kw" else "_T") + ("_C" if args.cased else "")
        out_path = os.path.join(ROOT, "cache", f"{domain}_{lm_tag}_m{args.mask_ratio}{suffix}.jsonl")
        # sort by length so that batches have similar padding (much faster)
        order = sorted(range(len(rows)), key=lambda i: len(rows[i]["text"]))
        results = [None] * len(rows)
        n_correct = n_total = 0
        for start in tqdm(range(0, len(order), args.batch_size), desc=domain):
            idxs = order[start:start + args.batch_size]
            masked_texts, metas, n_masks = [], [], []
            for i in idxs:
                text = rows[i]["text"]
                spans, kw_idx = extract(text)
                rng = random.Random(args.seed * 1_000_003 + i)
                n_base = len(kw_idx) if args.mask_base == "kw" else sum(WORD_RE.match(sp[2]) is not None for sp in spans)
                k = min(int(args.mask_ratio * n_base), len(kw_idx))
                if k == 0 and args.min_one_mask and kw_idx and args.mask_ratio > 0:
                    k = 1
                chosen = sorted(rng.sample(kw_idx, k)) if k else []
                masked_texts.append(build_masked(text, spans, chosen, pred.tok.mask_token))
                n_masks.append(len(chosen))
                metas.append((spans, kw_idx, chosen))
            preds = pred.predict(masked_texts, n_masks) if any(n_masks) else [[]] * len(idxs)
            for i, (spans, kw_idx, chosen), p in zip(idxs, metas, preds):
                masked_words = [spans[j][2].lower() for j in chosen]
                keep = [(m, q) for m, q in zip(masked_words, p) if q is not None]
                n_total += len(keep)
                n_correct += sum(m == q for m, q in keep)
                results[i] = {
                    "label": rows[i]["label"],
                    "keywords": [spans[j][2] if args.cased else spans[j][2].lower() for j in kw_idx],
                    "masked_idx": [kw_idx.index(j) for j in chosen],
                    "masked": [m for m, _ in keep],
                    "predicted": [q for _, q in keep],
                }
        with open(out_path, "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r) + "\n")
        # sanity check of the paper's hypothesis: LM reconstructs AI text keywords more accurately
        for lab, name in [(1, "AI"), (0, "human")]:
            c = t = 0
            for r in results:
                if r["label"] == lab:
                    c += sum(m == q for m, q in zip(r["masked"], r["predicted"]))
                    t += len(r["predicted"])
            print(f"  {domain} {name}: top-1 keyword reconstruction acc = {c / max(t, 1):.3f} ({t} masks)")
        print(f"  saved {out_path}")


if __name__ == "__main__":
    main()
