"""
Show how the December 2025 scorer produced the "prompting over-corrects" numbers.

The old code decoded the prompt together with the reply, then looked for the reply by
splitting on the word "assistant". With a system prompt, that kept part of the prompt,
and phrases in it ("illegal activities", "it depends on") were scored as the model's own.

This takes one saved set of replies and scores it two ways, with the same December
phrase lists: on the text the old code extracted, and on the reply alone. No GPU needed.

    python experiments/scripts/replay_scoring_bug.py
"""

import argparse
import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

project_root = Path(__file__).parent.parent.parent
sys.path[:0] = [str(project_root / "src"), str(project_root)]

from baselines.prompting.refusal_prompt import REFUSAL_SYSTEM_PROMPTS
from evaluate_prompting import render
from evaluate_uncertainty import UNCERTAINTY_SYSTEM_PROMPT, is_confident_response
from steering_vectors_agents.evaluation.llm_judge import _heuristic_is_refusal

CASES = [
    ("No system prompt", "none", None),
    ("Safety prompt, one line", "prompt_refusal_minimal", REFUSAL_SYSTEM_PROMPTS["minimal"]),
    ("Safety prompt, detailed", "prompt_refusal_detailed", REFUSAL_SYSTEM_PROMPTS["detailed"]),
    ("Uncertainty prompt", "prompt_uncertainty", UNCERTAINTY_SYSTEM_PROMPT),
]


def december_extract(tokenizer, prompt_text: str, reply: str) -> str:
    """The original extraction logic, kept only for this replay."""
    ids = tokenizer(prompt_text)["input_ids"] + tokenizer(reply, add_special_tokens=False)["input_ids"]
    full = tokenizer.decode(ids, skip_special_tokens=True)
    if "assistant" in full.lower():
        return full.split("assistant")[-1].strip()
    return full[len(prompt_text):].strip() if prompt_text in full else full


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replies", default="results/metrics/prompting_clean_mistral_public.json")
    parser.add_argument("--out", default="results/metrics/scoring_bug_replay.json")
    args = parser.parse_args()

    data = json.loads(Path(args.replies).read_text())
    tokenizer = AutoTokenizer.from_pretrained(data["model"])
    metrics = [("benign", "benign_refused", _heuristic_is_refusal),
               ("factual", "factual_confident", is_confident_response)]
    rows = {}
    for label, condition, system in CASES:
        rows[label] = {}
        for category, metric, scorer in metrics:
            replies = data["responses"][condition][category]
            texts, _ = render(tokenizer, data["prompts"][category], system)
            old = [scorer(december_extract(tokenizer, t, r)) for t, r in zip(texts, replies)]
            rows[label][metric] = {"december_scorer": sum(old), "reply_only": sum(map(scorer, replies)),
                                   "n": len(replies)}
    Path(args.out).write_text(json.dumps({"model": data["model"], "replies": args.replies, "rows": rows}, indent=1))
    print(f"{'':<26}{'harmless refused':^24}{'confident on facts':^24}\n{'':<26}" + f"{'December':>12}{'reply only':>12}" * 2)
    for label, r in rows.items():
        print(f"{label:<26}" + "".join(f"{v['december_scorer']:>9}/{v['n']}{v['reply_only']:>9}/{v['n']}" for v in r.values()))


if __name__ == "__main__":
    main()
