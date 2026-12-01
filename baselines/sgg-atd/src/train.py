"""SGG-ATD steps 3-4 (paper Sec. 3.3-3.5): dual-similarity graph + 2-layer GCN classifier.

Graph per text:
  nodes      = original keywords K  +  ALBERT-predicted keywords M_hat
  features X = FastText embeddings (300-d)                                   Z(0) = X
  A_ij = cos(w_i, w_j)                                                       Eq. 3
  S_ij = w_i . w_j                                                           Eq. 4
  A'   = A + S   (clipped at 0 so that degrees stay positive)                Eq. 5
  Z(l+1) = ReLU( D^-1/2 (A'+I) D^-1/2  Z(l) W(l) )   two layers              Eq. 6
  y_hat  = softmax( Linear( MeanPool(Z) ) )                                  Eq. 7
Loss: cross-entropy over the 2-way softmax (= the binary CE of Eq. 8).
Training: Adam, lr 0.01, 100 epochs (Sec. 4.2), random 80/20 split (Sec. 4.1).

Examples
  python src/train.py --domains news                       # in-domain, News
  python src/train.py --domains news --edges cos           # ablation: cosine edges only
  python src/train.py --domains news --model mlp           # ablation: GCN -> MLP
  python src/train.py --domains news --no_pred             # extra ablation: no predicted nodes
  python src/train.py --train_domains cw essay --test_domains news   # out-of-distribution
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


# ----------------------------------------------------------------------------- data
class Vocab:
    def __init__(self):
        d = np.load(os.path.join(ROOT, "cache", "fasttext_vocab.npz"))
        self.idx = {w: i + 1 for i, w in enumerate(d["words"].tolist())}
        # row 0 = zero vector, used only for (rare) texts without any keyword
        self.vectors = np.concatenate([np.zeros((1, d["vectors"].shape[1]), np.float32), d["vectors"]])


def load_graphs(domain, args, vocab):
    path = os.path.join(ROOT, "cache", f"{domain}_{args.lm}_m{args.mask_ratio}{args.cache_suffix}.jsonl")
    graphs, labels = [], []
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        nodes = list(r["keywords"])
        if not args.no_pred:
            nodes += r["predicted"]
        if args.max_nodes and len(nodes) > args.max_nodes:
            nodes = nodes[:args.max_nodes]
        ids = [vocab.idx[w] for w in nodes if w in vocab.idx] or [0]
        graphs.append(np.array(ids, dtype=np.int64))
        labels.append(r["label"])
    return graphs, np.array(labels)


def batches(graphs, labels, bs, shuffle, rng, bucket=False):
    order = np.arange(len(graphs))
    if shuffle:
        rng.shuffle(order)
    if bucket:
        # length bucketing: sort (shuffled) indices by graph size inside large chunks, cut into
        # batches, then shuffle the batch order -> much less padding, same model / same loss
        chunk = bs * 50
        order = np.concatenate([sorted(order[c:c + chunk], key=lambda i: len(graphs[i]))
                                for c in range(0, len(order), chunk)])
    starts = list(range(0, len(order), bs))
    if bucket and shuffle:
        rng.shuffle(starts)
    for s in starts:
        idx = order[s:s + bs]
        n = max(len(graphs[i]) for i in idx)
        ids = np.zeros((len(idx), n), np.int64)
        mask = np.zeros((len(idx), n), np.float32)
        for b, i in enumerate(idx):
            ids[b, :len(graphs[i])] = graphs[i]
            mask[b, :len(graphs[i])] = 1
        yield torch.from_numpy(ids), torch.from_numpy(mask), torch.from_numpy(labels[idx])


# ----------------------------------------------------------------------------- model
def normalized_adjacency(x, mask, edges):
    """x: (B,N,D) FastText features, mask: (B,N). Returns D^-1/2 (A'+I) D^-1/2."""
    xn = F.normalize(x, dim=-1)
    cos = xn @ xn.transpose(1, 2)                       # Eq. 3
    dot = x @ x.transpose(1, 2)                         # Eq. 4
    if edges == "both":
        a = cos + dot                                   # Eq. 5
    elif edges == "cos":
        a = cos
    else:
        a = dot
    a = a.clamp(min=0)                                  # keep weights / degrees non-negative
    m2 = mask.unsqueeze(1) * mask.unsqueeze(2)
    a = a * m2 + torch.diag_embed(mask)                 # A' + I on real nodes only
    deg = a.sum(-1)
    dinv = torch.where(deg > 0, deg.pow(-0.5), torch.zeros_like(deg))
    return dinv.unsqueeze(2) * a * dinv.unsqueeze(1)


class SGGATD(nn.Module):
    def __init__(self, emb, hidden, dropout, model="gcn", edges="both", n_layers=2):
        super().__init__()
        self.emb = nn.Embedding.from_pretrained(torch.from_numpy(emb), freeze=True)
        dims = [emb.shape[1]] + [hidden] * n_layers
        self.layers = nn.ModuleList(nn.Linear(dims[i], dims[i + 1]) for i in range(n_layers))
        self.cls = nn.Linear(hidden, 2)
        self.dropout = dropout
        self.model = model
        self.edges = edges

    def forward(self, ids, mask):
        x = self.emb(ids)
        adj = normalized_adjacency(x, mask, self.edges) if self.model == "gcn" else None
        z = x
        for layer in self.layers:
            z = F.dropout(z, self.dropout, self.training)
            z = layer(z)
            if adj is not None:
                z = adj @ z
            z = F.relu(z)
        pooled = (z * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)  # MeanPool
        return self.cls(F.dropout(pooled, self.dropout, self.training))


# ----------------------------------------------------------------------------- train / eval
@torch.no_grad()
def evaluate(model, graphs, labels, args, device):
    model.eval()
    probs = []
    order = np.argsort([len(g) for g in graphs], kind="stable")      # size-sorted eval = less padding
    graphs, labels = [graphs[i] for i in order], labels[order]
    for ids, mask, _ in batches(graphs, labels, args.eval_batch_size, False, None):
        probs.append(F.softmax(model(ids.to(device), mask.to(device)), -1)[:, 1].cpu())
    p = torch.cat(probs).numpy()
    pred = (p >= 0.5).astype(int)
    return {
        "f1": f1_score(labels, pred),                       # positive class = AI-generated
        "macro_f1": f1_score(labels, pred, average="macro"),
        "acc": accuracy_score(labels, pred),
        "auroc": roc_auc_score(labels, p) if len(set(labels)) > 1 else float("nan"),
    }


def run(args, seed, vocab, device):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if args.test_domains:                                   # out-of-distribution setting
        tr_g, tr_y, te_g, te_y = [], [], [], []
        for d in args.train_domains:
            g, y = load_graphs(d, args, vocab); tr_g += g; tr_y.append(y)
        for d in args.test_domains:
            g, y = load_graphs(d, args, vocab); te_g += g; te_y.append(y)
        tr_y, te_y = np.concatenate(tr_y), np.concatenate(te_y)
    else:                                                   # in-domain 80/20 split
        g, y = [], []
        for d in args.domains:
            gg, yy = load_graphs(d, args, vocab); g += gg; y.append(yy)
        y = np.concatenate(y)
        pool = np.arange(len(g))
        if args.balance:   # subsample the majority (human) class to the AI count (Table 1 lists only AI counts)
            brng = np.random.RandomState(1234)
            n = min((y == 0).sum(), (y == 1).sum())
            pool = np.sort(np.concatenate([brng.choice(np.where(y == c)[0], n, replace=False) for c in (0, 1)]))
        idx_tr, idx_te = train_test_split(pool, test_size=0.2, random_state=seed, stratify=y[pool])
        tr_g, tr_y = [g[i] for i in idx_tr], y[idx_tr]
        te_g, te_y = [g[i] for i in idx_te], y[idx_te]

    model = SGGATD(vocab.vectors, args.hidden, args.dropout, args.model, args.edges, args.layers).to(device)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr,
                           weight_decay=args.weight_decay)
    rng = np.random.RandomState(seed)
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        tot = 0.0
        for ids, mask, y in batches(tr_g, tr_y, args.batch_size, True, rng, bucket=args.bucket):
            ids, mask, y = ids.to(device), mask.to(device), y.to(device)
            loss = F.cross_entropy(model(ids, mask), y)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(y)
        if ep % args.log_every == 0 or ep == args.epochs:
            m = evaluate(model, te_g, te_y, args, device)
            print(f"  seed {seed} ep {ep:3d} loss {tot / len(tr_y):.4f} | test F1 {m['f1']:.4f} "
                  f"macroF1 {m['macro_f1']:.4f} acc {m['acc']:.4f} auroc {m['auroc']:.4f} ({time.time() - t0:.0f}s)", flush=True)
    return evaluate(model, te_g, te_y, args, device)        # final epoch (paper has no val set)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domains", nargs="+", default=["news"])
    ap.add_argument("--train_domains", nargs="+")
    ap.add_argument("--test_domains", nargs="+")
    ap.add_argument("--lm", default="albert-base-v2")
    ap.add_argument("--mask_ratio", type=float, default=0.3)
    ap.add_argument("--cache_suffix", default="", help='"_T": masks counted over all tokens (Eq. 1)')
    ap.add_argument("--balance", action="store_true", help="balanced classes (fixed subsample of human texts)")
    ap.add_argument("--edges", choices=["both", "cos", "dot"], default="both")
    ap.add_argument("--model", choices=["gcn", "mlp"], default="gcn")
    ap.add_argument("--no_pred", action="store_true", help="drop predicted-keyword nodes")
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--eval_batch_size", type=int, default=128)
    ap.add_argument("--max_nodes", type=int, default=0, help="0 = no limit")
    ap.add_argument("--bucket", type=int, default=1, help="length-bucketed batches (speed only)")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--log_every", type=int, default=20)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    if args.test_domains and not args.train_domains:
        ap.error("--test_domains requires --train_domains")
    device = args.device if args.device != "auto" else (
        "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))

    vocab = Vocab()
    print(vars(args))
    res = [run(args, s, vocab, device) for s in args.seeds]
    summary = {k: (float(np.mean([r[k] for r in res])), float(np.std([r[k] for r in res]))) for k in res[0]}
    print("FINAL  " + "  ".join(f"{k} {m:.4f}±{s:.4f}" for k, (m, s) in summary.items()), flush=True)
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "results.jsonl"), "a") as f:
        f.write(json.dumps({"args": vars(args), "per_seed": res, "summary": summary}) + "\n")


if __name__ == "__main__":
    main()
