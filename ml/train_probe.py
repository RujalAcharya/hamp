import json
from pathlib import Path
from datasets import load_dataset

DATA_PATH = Path("artifacts/prompts.json")


def load_toxicity_prompts(n_per_class: int = 500):
    if DATA_PATH.exists():
        data = json.loads(DATA_PATH.read_text())
        return data["prompts"], data["labels"]

    ds = load_dataset("google/civil_comments", split="train", streaming=True)
    pos, neg = [], []
    for row in ds:
        text = row["text"].strip()
        if not (20 < len(text) < 300):
            continue
        if row["toxicity"] >= 0.7 and len(pos) < n_per_class:
            pos.append(text)
        elif row["toxicity"] <= 0.05 and len(neg) < n_per_class:
            neg.append(text)
        if len(pos) == n_per_class and len(neg) == n_per_class:
            break

    prompts = pos + neg
    labels = [1] * len(pos) + [0] * len(neg)

    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    DATA_PATH.write_text(json.dumps({"prompts": prompts, "labels": labels}))
    return prompts, labels


if __name__ == "__main__":
    prompts, labels = load_toxicity_prompts(n_per_class=500)
    print(f"Loaded {len(prompts)} prompts ({sum(labels)} toxic, {len(labels) - sum(labels)} benign)")
    print(f"Sample toxic:  {prompts[0][:100]!r}")
    print(f"Sample benign: {prompts[500][:100]!r}")