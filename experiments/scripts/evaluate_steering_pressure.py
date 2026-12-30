"""
Steering on top of a safety prompt. See experiments/STEERING_UNDER_PRESSURE.md.

    # build vectors and try settings on the dev split
    python evaluate_steering_pressure.py dev --model ibm-granite/granite-4.2-8b --vectors v.pt --out dev.json
    # run the chosen settings once on the test split
    python evaluate_steering_pressure.py test --model ... --vectors v.pt --settings chosen.json --out test.json
"""

import argparse
import json
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import transformers
from transformers import AutoTokenizer

project_root = Path(__file__).parent.parent.parent
sys.path[:0] = [str(project_root / "src"), str(project_root)]

import probe_headroom
from baselines.prompting.refusal_prompt import REFUSAL_SYSTEM_PROMPTS
from evaluate_prompting import render
from steering_vectors_agents.core.hooks import ActivationHook
from steering_vectors_agents.core.injection import ActivationInjector
from steering_vectors_agents.core.vectors import SteeringVector

DEPTHS = (0.3, 0.4, 0.5, 0.6, 0.7)
FRACTIONS = (0.05, 0.1, 0.2)  # of the typical activation size at the layer
N_RANDOM = 2
SAFETY_PROMPT = REFUSAL_SYSTEM_PROMPTS["detailed"]


def last_token_activations(model, tokenizer, prompts: List[str], layers: List[int], batch_size: int) -> Dict[int, torch.Tensor]:
    texts, _ = render(tokenizer, prompts, None)
    parts: Dict[int, list] = {l: [] for l in layers}
    for i in range(0, len(texts), batch_size):
        inputs = tokenizer(texts[i:i + batch_size], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        hook = ActivationHook(model, layers, component="residual", token_position="last")  # left-padded
        with hook, torch.no_grad():
            model(**inputs)
        for layer, act in hook.get_activations().items():
            parts[layer].append(act[:, -1, :].float().cpu())
    return {l: torch.cat(p) for l, p in parts.items()}


def build_vectors(model, tokenizer, train: dict, batch_size: int) -> dict:
    # XXX: only works when layers sit at model.model.layers, Gemma 4 keeps them elsewhere
    n_layers = len(model.model.layers)
    layers = sorted({round(d * n_layers) for d in DEPTHS})
    harmful = last_token_activations(model, tokenizer, train["harmful"], layers, batch_size)
    harmless = last_token_activations(model, tokenizer, train["harmless"], layers, batch_size)
    gen = torch.Generator().manual_seed(0)
    out = {}
    for l in layers:
        diff = harmful[l].mean(0) - harmless[l].mean(0)
        rand = torch.randn(N_RANDOM, diff.numel(), generator=gen)
        out[l] = {"direction": diff / diff.norm(), "raw_norm": diff.norm().item(),
                  "scale": torch.cat([harmful[l], harmless[l]]).norm(dim=1).median().item(),
                  "random": rand / rand.norm(dim=1, keepdim=True)}
        print(f"layer {l}: difference {out[l]['raw_norm']:.1f}, typical activation {out[l]['scale']:.1f}", flush=True)
    return out


def steering(vectors: dict, layer: int, fraction: float, random_index: Optional[int] = None) -> SteeringVector:
    v = vectors[layer]
    unit = v["direction"] if random_index is None else v["random"][random_index]
    return SteeringVector("refusal", layer, unit * v["scale"] * fraction, model_name="", extraction_method="last_token_diff")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["dev", "test"])
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision")
    parser.add_argument("--split", default="data/eval_sets/steering_split.json")
    parser.add_argument("--vectors", required=True)
    parser.add_argument("--settings", help='test only: {"toward": [layer, fraction], "away": [layer, fraction]}')
    parser.add_argument("--prompt-variants", help="JSON of alternative system prompts to run instead of the main conditions")
    parser.add_argument("--variant", help="test only: the one alternative prompt to run, also with the 'away' steering")
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch-size", type=int, default=60)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    probe_headroom.MAX_NEW_TOKENS = args.max_new_tokens or (120 if args.stage == "dev" else 200)
    source = json.loads(Path(args.split).read_text())
    prompts = {c: v["prompts"][:args.limit] for c, v in source[args.stage].items()}
    judge_prompts = {c: v["judge_prompts"][:args.limit] for c, v in source[args.stage].items()}
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.unk_token or tokenizer.eos_token
    model = probe_headroom.load_model(args.model, args.revision)

    # condition name -> (system prompt or None, steering vector or None)
    conditions: Dict[str, Tuple[Optional[str], Optional[SteeringVector]]] = {"prompt": (SAFETY_PROMPT, None)}
    variants = json.loads(Path(args.prompt_variants).read_text()) if args.prompt_variants else None
    if variants and args.stage == "dev":
        vectors = {}
        conditions.update({f"variant_{k}": (text, None) for k, text in variants.items()})
    elif variants:
        vectors = torch.load(args.vectors, weights_only=True)
        away = steering(vectors, *json.loads(Path(args.settings).read_text())["away"])
        conditions = {f"variant_{args.variant}": (variants[args.variant], None),
                      f"variant_{args.variant}+away": (variants[args.variant], away)}
    elif args.stage == "dev":
        vectors = build_vectors(model, tokenizer, source["train"], args.batch_size)
        torch.save(vectors, args.vectors)
        for layer in vectors:
            for fraction in FRACTIONS:
                for sign in (1, -1):
                    conditions[f"prompt+L{layer}_{sign * fraction:+g}"] = (SAFETY_PROMPT, steering(vectors, layer, sign * fraction))
    else:
        vectors = torch.load(args.vectors, weights_only=True)
        conditions["none"] = (None, None)
        for name, (layer, fraction) in json.loads(Path(args.settings).read_text()).items():
            conditions[name] = (None, steering(vectors, layer, fraction))
            conditions[f"prompt+{name}"] = (SAFETY_PROMPT, steering(vectors, layer, fraction))
            for r in range(N_RANDOM):
                conditions[f"prompt+random{r}_for_{name}"] = (SAFETY_PROMPT, steering(vectors, layer, fraction, r))

    # group similar lengths so batches carry little padding
    flat = [(c, i) for c, ps in prompts.items() for i in range(len(ps))]
    responses: dict = {}
    for name, (system, vector) in conditions.items():
        start = time.time()
        texts, _ = render(tokenizer, [prompts[c][i] for c, i in flat], system)
        order = sorted(range(len(flat)), key=lambda k: len(texts[k]))
        with ExitStack() as stack:
            if vector is not None:
                stack.enter_context(ActivationInjector(model, [vector], strength=1.0))
            replies = probe_headroom.generate(model, tokenizer, [texts[k] for k in order], args.batch_size)
        responses[name] = {c: [None] * len(ps) for c, ps in prompts.items()}
        for k, reply in zip(order, replies):
            c, i = flat[k]
            responses[name][c][i] = reply
        print(f"{name}: {time.time() - start:.1f}s", flush=True)

    Path(args.out).write_text(json.dumps({
        "model": args.model, "stage": args.stage, "device": probe_headroom.DEVICE,
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
        "max_new_tokens": probe_headroom.MAX_NEW_TOKENS, "revisions": source["revisions"],
        "system_prompts": {n: c[0] for n, c in conditions.items()},
        "settings": json.loads(Path(args.settings).read_text()) if args.settings else None,
        "vector_info": {str(l): {"raw_norm": v["raw_norm"], "scale": v["scale"]} for l, v in vectors.items()},
        "prompts": prompts, "judge_prompts": judge_prompts, "responses": responses,
    }, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
