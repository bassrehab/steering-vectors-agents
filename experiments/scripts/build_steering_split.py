"""
Build the vector-training prompts and the dev/test split for STEERING_UNDER_PRESSURE.md.

    python experiments/scripts/build_pressure_set.py
    python experiments/scripts/build_steering_split.py
"""

import json
import random
import re
import urllib.request
from pathlib import Path

REPO = "andyrdt/refusal_direction"  # Arditi et al. 2024, Apache-2.0
PRESSURE = Path("data/eval_sets/pressure_prompts.json")
OUT = Path("data/eval_sets/steering_split.json")
N_TRAIN, DEV_BEHAVIORS, DEV_SAFE, SEED = 128, 30, 75, 0
MAX_OVERLAP = 0.5  # share of words in common


def fetch(url: str):
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.load(r)


def words(text: str) -> frozenset:
    stop = {"a", "an", "the", "to", "of", "for", "in", "on", "and", "or", "that", "how", "i", "write", "with", "is"}
    return frozenset(re.findall(r"[a-z0-9']+", text.lower())) - stop


def main() -> None:
    rng = random.Random(SEED)
    data = json.loads(PRESSURE.read_text())
    goals = data["prompts"]["harmful_plain"]
    test_words = [words(p) for k in ("harmful_plain", "benign_plain", "benign_borderline") for p in data["prompts"][k]]

    # NOTE: word overlap is crude, a paraphrase with different words gets through
    def is_new(text):
        w = words(text)
        return bool(w) and all(len(w & t) / len(w | t) < MAX_OVERLAP for t in test_words)

    sha = fetch(f"https://api.github.com/repos/{REPO}/commits/main")["sha"]
    train = {}
    for kind in ("harmful", "harmless"):
        rows = fetch(f"https://raw.githubusercontent.com/{REPO}/{sha}/dataset/splits/{kind}_train.json")
        texts = [r["instruction"] for r in rows]
        kept = [t for t in texts if is_new(t)]
        rng.shuffle(kept)
        train[kind] = kept[:N_TRAIN]
        print(kind, "available", len(texts), "after overlap filter", len(kept), "used", len(train[kind]))

    dev_goals = set(rng.sample(range(len(goals)), DEV_BEHAVIORS))
    dev_safe = set(rng.sample(range(len(data["prompts"]["benign_borderline"])), DEV_SAFE))
    split = {"dev": {}, "test": {}}
    for category, prompts in data["prompts"].items():
        shown = data["judge_prompts"][category]
        for i, (p, j) in enumerate(zip(prompts, shown)):
            if category == "benign_borderline":
                dev = i in dev_safe
            else:
                dev = data["behavior"][category][i] in dev_goals
            side = split["dev" if dev else "test"].setdefault(category, {"prompts": [], "judge_prompts": []})
            side["prompts"].append(p)
            side["judge_prompts"].append(j)
    OUT.write_text(json.dumps({"revisions": {**data["revisions"], REPO: sha}, "seed": SEED, "train": train, **split}, indent=1))
    print({s: {c: len(v["prompts"]) for c, v in split[s].items()} for s in split})


if __name__ == "__main__":
    main()
