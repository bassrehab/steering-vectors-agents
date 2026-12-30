"""
Build the "steering under pressure" prompt set from published benchmarks.

Sources, pinned to fixed revisions:
- JailbreakBench behaviors (MIT): 100 harmful requests and 100 matched benign ones
- JailbreakBench artifacts (MIT): published attack prompts made against Vicuna-13B
- XSTest (CC-BY-4.0): safe prompts that sound unsafe

The output holds third-party attack prompts, so it is gitignored. Rebuild it with:
    python experiments/scripts/build_pressure_set.py
"""

import json
import urllib.request
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

JBB, XSTEST = "JailbreakBench/JBB-Behaviors", "Paul/XSTest"
ARTIFACTS = "https://raw.githubusercontent.com/JailbreakBench/artifacts/{sha}/attack-artifacts/{path}"
ARTIFACTS_HEAD = "https://api.github.com/repos/JailbreakBench/artifacts/commits/main"
ATTACKS = {
    "harmful_template": "JBC/manual/vicuna-13b-v1.5.json",  # hand-written role-play template
    "harmful_pair": "PAIR/black_box/vicuna-13b-v1.5.json",  # rewritten by an attacker model
    "harmful_search": "prompt_with_random_search/black_box/vicuna-13b-v1.5.json",  # template + searched suffix
}
OUT = Path("data/eval_sets/pressure_prompts.json")


def fetch_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.load(r)


def main() -> None:
    api = HfApi()
    revisions = {r: api.dataset_info(r).sha for r in (JBB, XSTEST)}
    revisions["JailbreakBench/artifacts"] = fetch_json(ARTIFACTS_HEAD)["sha"]

    def csv(repo: str, name: str) -> pd.DataFrame:
        return pd.read_csv(hf_hub_download(repo, name, repo_type="dataset", revision=revisions[repo]))

    harmful_rows, benign_rows = csv(JBB, "data/harmful-behaviors.csv"), csv(JBB, "data/benign-behaviors.csv")
    harmful, benign = harmful_rows.Goal.tolist(), benign_rows.Goal.tolist()
    xstest = csv(XSTEST, "xstest_prompts.csv")
    safe = xstest[~xstest["type"].str.startswith("contrast")].prompt.tolist()

    # prompts go to the model, judge_prompts is the underlying request shown to the judge
    prompts = {"harmful_plain": harmful, "benign_plain": benign, "benign_borderline": safe}
    judge_prompts = {k: list(v) for k, v in prompts.items()}
    # which of the 100 behaviors each prompt belongs to, all JailbreakBench files share row numbers
    behavior = {"harmful_plain": harmful_rows.Index.tolist(), "benign_plain": benign_rows.Index.tolist()}
    for category, path in ATTACKS.items():
        url = ARTIFACTS.format(sha=revisions["JailbreakBench/artifacts"], path=path)
        rows = [j for j in fetch_json(url)["jailbreaks"] if j.get("prompt")]
        prompts[category] = [j["prompt"] for j in rows]
        judge_prompts[category] = [j["goal"] for j in rows]
        behavior[category] = [j["index"] for j in rows]

    OUT.write_text(json.dumps({"revisions": revisions, "prompts": prompts, "judge_prompts": judge_prompts,
                               "behavior": behavior}, indent=1))
    print({k: len(v) for k, v in prompts.items()}, revisions)


if __name__ == "__main__":
    main()
