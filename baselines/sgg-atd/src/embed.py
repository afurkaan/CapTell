"""Look up FastText vectors (paper Sec. 3.3; Bojanowski et al., 2017) for every keyword
and every predicted keyword in the cache, and store them in a small file.

The full FastText model (cc.en.300.bin, ~7 GB in RAM) is loaded once; because it has
sub-word n-grams, OOV words still receive a vector. New words are appended to the
existing table, so re-running after creating new caches is cheap to use downstream.

Output: cache/fasttext_vocab.npz  with arrays  words (str), vectors (float32, N x 300)
"""
import glob
import json
import os

import numpy as np
from gensim.models.fasttext import load_facebook_vectors

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "cache", "fasttext_vocab.npz")
MODEL = os.path.join(ROOT, "models", "cc.en.300.bin")


def main():
    vocab = set()
    for path in glob.glob(os.path.join(ROOT, "cache", "*_m*.jsonl")):
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            vocab.update(r["keywords"])
            vocab.update(r["predicted"])
    old = {}
    if os.path.exists(OUT):
        d = np.load(OUT)
        old = dict(zip(d["words"].tolist(), d["vectors"]))
    new = sorted(vocab - set(old))
    print(f"vocab {len(vocab)}, already embedded {len(old)}, new {len(new)}")
    if new:
        print("loading FastText model (takes a few minutes)...")
        kv = load_facebook_vectors(MODEL)
        for w in new:
            old[w] = kv[w].astype(np.float32)
    words = sorted(old)
    np.savez(OUT, words=np.array(words), vectors=np.stack([old[w] for w in words]))
    print("saved", OUT, len(words))


if __name__ == "__main__":
    main()
