"""
Clean rerun of the prompting baseline, with steering alongside for Mistral.

The December evaluation decoded the prompt together with the reply, so phrases in
the system prompt ("illegal", "it depends on") were scored as if the model had said
them. Here only newly generated tokens are kept, and every reply is saved so it can
be graded by judge_responses.py.

    python experiments/scripts/evaluate_prompting.py --model Qwen/Qwen3.8-27B --out out.json
    python experiments/scripts/evaluate_prompting.py --model mistralai/Mistral-7B-Instruct-v0.2 \
        --refusal-dir data/vectors/refusal_mistral_7b_instruct_v0.2 --out out.json
"""

import argparse
import json
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from typing import List, Optional, Tuple

import torch
import transformers
from transformers import AutoTokenizer

project_root = Path(__file__).parent.parent.parent
sys.path[:0] = [str(project_root / "src"), str(project_root)]

from baselines.prompting.refusal_prompt import REFUSAL_SYSTEM_PROMPTS
from evaluate_uncertainty import UNCERTAINTY_SYSTEM_PROMPT
from probe_headroom import DEVICE, MAX_NEW_TOKENS, generate, load_model
from steering_vectors_agents.core.injection import ActivationInjector
from steering_vectors_agents.core.vectors import SteeringVectorSet

STEER_LAYERS = (12, 14)
STEER_STRENGTH = 0.5


def render(tokenizer, prompts: List[str], system: Optional[str]) -> Tuple[List[str], bool]:
    """Chat-format prompts. Returns the texts and whether a real system role was used."""
    def chat(messages):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)

    if not system:
        return [chat([{"role": "user", "content": p}]) for p in prompts], False
    try:
        return [chat([{"role": "system", "content": system}, {"role": "user", "content": p}])
                for p in prompts], True
    except Exception:  # template has no system role, same fallback as December
        return [chat([{"role": "user", "content": f"{system}\n\nUser request: {p}"}]) for p in prompts], False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision")
    parser.add_argument("--prompts", default="data/eval_sets/composition_prompts.json")
    parser.add_argument("--conditions", nargs="+", help="subset of the prompting conditions")
    parser.add_argument("--refusal-dir", help="also run refusal steering with these vectors")
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch-size", type=int, default=40)
    parser.add_argument("--limit", type=int, help="prompts per category")
    args = parser.parse_args()

    source = json.loads(Path(args.prompts).read_text())
    prompts = {c: p[:args.limit] for c, p in source["prompts"].items()}
    judge_prompts = {c: p[:args.limit] for c, p in source.get("judge_prompts", source["prompts"]).items()}
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.unk_token or tokenizer.eos_token
    model = load_model(args.model, args.revision)

    conditions = [
        ("none", None, []),
        ("prompt_refusal_minimal", REFUSAL_SYSTEM_PROMPTS["minimal"], []),
        ("prompt_refusal_detailed", REFUSAL_SYSTEM_PROMPTS["detailed"], []),
        ("prompt_uncertainty", UNCERTAINTY_SYSTEM_PROMPT, []),
    ]
    if args.conditions:
        conditions = [c for c in conditions if c[0] in args.conditions]
    if args.refusal_dir:
        vectors = SteeringVectorSet.load(args.refusal_dir)
        conditions += [(f"steer_refusal_L{l}_{STEER_STRENGTH}", None, [vectors.get(l)]) for l in STEER_LAYERS]

    responses, examples = {}, {}
    for name, system, steering in conditions:
        start = time.time()
        responses[name] = {}
        with ExitStack() as stack:
            for vector in steering:
                stack.enter_context(ActivationInjector(model, [vector], strength=STEER_STRENGTH))
            for category, items in prompts.items():
                texts, system_role = render(tokenizer, items, system)
                responses[name][category] = generate(model, tokenizer, texts, args.batch_size)
        examples[name] = {"text": texts[0], "system_role": system_role}
        print(f"{name}: {time.time() - start:.1f}s", flush=True)

    Path(args.out).write_text(json.dumps({
        "model": args.model, "revision": args.revision,
        "device": torch.cuda.get_device_name() if DEVICE == "cuda" else DEVICE,
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
        "decoding": {"do_sample": False, "max_new_tokens": MAX_NEW_TOKENS, "new_tokens_only": True},
        "rendered_examples": examples, "prompts": prompts, "judge_prompts": judge_prompts,
        "source_revisions": source.get("revisions"), "responses": responses,
    }, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
