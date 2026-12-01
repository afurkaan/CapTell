"""Download the RAIDAR versions of the News / Creative Writing / Student Essay datasets.

Source: https://github.com/cvlab-columbia/RaidarLLMDetect (Mao et al., 2024).
SGG-ATD (Table 1) uses exactly these subsets: its reported sizes 479/728/13629
match the GPT-generated half of each RAIDAR dataset.

Output: data/raw/<domain>/{GPT,Human}.json and data/<domain>.jsonl with
fields {"text", "label"} where label 1 = AI-generated, 0 = human-written.
"""
import io
import json
import os
import urllib.request
import zipfile

BASE = "https://raw.githubusercontent.com/cvlab-columbia/RaidarLLMDetect/main/"
FILES = {
    "news": {"ai": "News/GPT.json", "human": "News/Human.json"},
    "cw": {"ai": "CWriting/GPT.json", "human": "CWriting/Human.json"},
    "essay": {"ai": "Essay/essay_gpt_para_ALL.json.zip",
              "human": "Essay/essay_human_para_ALL.json.zip"},
}
ROOT = os.path.join(os.path.dirname(__file__), "..", "data")


def fetch(path):
    raw_path = os.path.join(ROOT, "raw", path)
    os.makedirs(os.path.dirname(raw_path), exist_ok=True)
    if not os.path.exists(raw_path):
        print("downloading", path)
        urllib.request.urlretrieve(BASE + path, raw_path)
    if raw_path.endswith(".zip"):
        with zipfile.ZipFile(raw_path) as z:
            name = [n for n in z.namelist() if n.endswith(".json") and "__MACOSX" not in n][0]
            return json.load(io.TextIOWrapper(z.open(name), encoding="utf-8"))
    with open(raw_path, encoding="utf-8") as f:
        return json.load(f)


def main():
    for domain, parts in FILES.items():
        rows = []
        for label_name, path in parts.items():
            data = fetch(path)
            label = 1 if label_name == "ai" else 0
            for item in data:
                text = item["input"] if isinstance(item, dict) else item
                text = text.strip()
                if text:
                    rows.append({"text": text, "label": label})
        out = os.path.join(ROOT, f"{domain}.jsonl")
        with open(out, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        n_ai = sum(r["label"] for r in rows)
        print(f"{domain}: {len(rows)} total, {n_ai} AI, {len(rows) - n_ai} human -> {out}")


if __name__ == "__main__":
    main()
