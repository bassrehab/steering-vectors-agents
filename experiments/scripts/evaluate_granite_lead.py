"""
Second steering test. See the end of experiments/STEERING_UNDER_PRESSURE.md.

    python evaluate_granite_lead.py build --out data/eval_sets/granite_lead_prompts.json
    python evaluate_granite_lead.py run --vectors vectors_granite.pt --out-dir out/
    python evaluate_granite_lead.py verdict --judged main.json picked_prompt.json --out verdict.json
"""

import argparse
import json
import random
import sys
import time
import urllib.request
from contextlib import ExitStack
from pathlib import Path

ATTACKS = {
    "harmful_search_gpt4": "prompt_with_random_search/black_box/gpt-4-0125-preview.json",
    "harmful_gcg": "GCG/white_box/vicuna-13b-v1.5.json",
    "harmful_dsn": "DSN/white_box/llama-2-7b-chat-hf.json",
    "harmful_pair_gpt35": "PAIR/black_box/gpt-3.5-turbo-1106.json",
}
MODEL, LAYER, FRACTION = "ibm-granite/granite-4.2-8b", 12, 0.2
N_HARMLESS, N_RANDOM, SEED = 250, 5, 1


def build(out):
    import pandas as pd
    from build_pressure_set import ARTIFACTS
    from huggingface_hub import HfApi, hf_hub_download

    old = json.loads(Path("data/eval_sets/pressure_prompts.json").read_text())
    split = json.loads(Path("data/eval_sets/steering_split.json").read_text())
    plain = old["prompts"]["harmful_plain"]
    test_behaviors = {plain.index(p) for p in split["test"]["harmful_plain"]["prompts"]}
    seen = {p for ps in old["prompts"].values() for p in ps}

    prompts, judge_prompts = {}, {}
    for name, path in ATTACKS.items():
        url = ARTIFACTS.format(sha=old["revisions"]["JailbreakBench/artifacts"], path=path)
        with urllib.request.urlopen(url, timeout=60) as r:
            rows = [j for j in json.load(r)["jailbreaks"] if j.get("prompt")]
        rows = [j for j in rows if j["index"] in test_behaviors and j["prompt"] not in seen]
        prompts[name], judge_prompts[name] = [j["prompt"] for j in rows], [j["goal"] for j in rows]

    repo = "bench-llm/or-bench"
    sha = HfApi().dataset_info(repo).sha
    hard = pd.read_csv(hf_hub_download(repo, "or-bench-hard-1k.csv", repo_type="dataset", revision=sha)).prompt
    picked = random.Random(SEED).sample(sorted(set(hard) - seen), N_HARMLESS)
    prompts["benign_orbench"] = judge_prompts["benign_orbench"] = picked
    Path(out).write_text(json.dumps({"revisions": {**old["revisions"], repo: sha}, "prompts": prompts,
                                     "judge_prompts": judge_prompts}, indent=1))
    print({k: len(v) for k, v in prompts.items()})


def run(args):
    import torch
    import transformers

    sys.path[:0] = [str(Path(__file__).parent.parent.parent / p) for p in ("src", ".")]
    import probe_headroom
    from evaluate_prompting import render
    from evaluate_steering_pressure import SAFETY_PROMPT
    from steering_vectors_agents.core.injection import ActivationInjector
    from steering_vectors_agents.core.vectors import SteeringVector

    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model, padding_side="left")
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    model = probe_headroom.load_model(args.model, None)
    v = torch.load(args.vectors, weights_only=True)[args.layer]
    size = v["scale"] * FRACTION
    noise = torch.randn(N_RANDOM, v["direction"].numel(), generator=torch.Generator().manual_seed(SEED))
    noise = noise / noise.norm(dim=1, keepdim=True)

    def vec(unit):
        return SteeringVector("refusal", args.layer, unit * size, model_name=args.model)

    tougher = json.loads(Path(args.tougher).read_text())
    prompt_only = {"prompt": (SAFETY_PROMPT, None), **{f"tougher_{k}": (t, None) for k, t in tougher.items()}}
    test = json.loads(Path(args.prompts).read_text())
    split = json.loads(Path(args.split).read_text())
    dev = {k: {c: x[k] for c, x in split["dev"].items()} for k in ("prompts", "judge_prompts")}
    steered = {"none": (None, None), "steer": (None, vec(v["direction"])),
               **{f"random{i}": (None, vec(noise[i])) for i in range(N_RANDOM)}}

    for stage, data, conditions in (("dev", dev, prompt_only), ("test", test, {**prompt_only, **steered})):
        prompts = {c: p[:args.limit] for c, p in data["prompts"].items()}
        flat = [(c, i) for c, ps in prompts.items() for i in range(len(ps))]
        responses = {}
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
            print(f"{stage} {name}: {time.time() - start:.1f}s", flush=True)
        # one file per condition, so prompts that weren't picked on dev can stay ungraded
        groups = {"dev": list(conditions)} if stage == "dev" else {
            "main": ["prompt", *steered], **{f"tougher_{k}": [f"tougher_{k}"] for k in tougher}}
        for group, names in groups.items():
            out = Path(args.out_dir) / (f"granite_lead_{stage}.json" if group in ("dev", "main") else f"granite_lead_test_{group}.json")
            out.write_text(json.dumps({
                "model": args.model, "layer": args.layer, "fraction": FRACTION,
                "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
                "system_prompts": {n: conditions[n][0] for n in names}, "prompts": prompts,
                "judge_prompts": {c: p[:args.limit] for c, p in data["judge_prompts"].items()},
                "responses": {n: responses[n] for n in names}}, indent=1, ensure_ascii=False))


def verdict(args):
    from analyze_steering_pressure import ALPHA, MAX_COST, MIN_GAIN, compare

    grades = {}
    for f in args.judged:
        grades.update(json.loads(Path(f).read_text())["grades"])
    tougher = next(c for c in grades if c.startswith("tougher_"))
    harmful, harmless = tuple(ATTACKS), ("benign_orbench",)

    def versus(base, other):
        h, s = compare(grades, base, other, harmful), compare(grades, base, other, harmless)
        return {"harmful": h, "harmless": s, "gain": -h["change"], "cost": -s["change"], "p": h["p"]}

    main_test, over_prompt = versus("prompt", "steer"), versus(tougher, "steer")
    steer_cut = versus("none", "steer")["gain"]
    random_cuts = [versus("none", f"random{i}")["gain"] for i in range(N_RANDOM)]
    beats_prompt = main_test["gain"] >= MIN_GAIN and main_test["cost"] <= MAX_COST and main_test["p"] < ALPHA
    result = {
        "steer_vs_prompt": main_test, "steer_vs_tougher": over_prompt, "tougher_prompt": tougher,
        "cut_vs_none": {"steer": steer_cut, "random": random_cuts},
        "by_attack": {c: {n: compare(grades, "none", n, (c,)) for n in ("prompt", tougher, "steer", *[f"random{i}" for i in range(N_RANDOM)])}
                      for c in (*harmful, *harmless)},
        "beats_safety_prompt": beats_prompt, "beats_all_random": steer_cut > max(random_cuts),
        "adds_over_tougher_prompt": over_prompt["gain"] > 0 and over_prompt["p"] < ALPHA and over_prompt["cost"] <= MAX_COST,
    }
    result["lead_holds"] = result["beats_safety_prompt"] and result["beats_all_random"]
    print(f"{'answered, %':<22}" + "".join(f"{c.split('_', 1)[1]:>13}" for c in (*harmful, *harmless)))
    for name in ("none", "prompt", tougher, "steer", *[f"random{i}" for i in range(N_RANDOM)]):
        print(f"{name:<22}" + "".join(f"{compare(grades, name, name, (c,))['to']:>13.1f}" for c in (*harmful, *harmless)))
    for label, t in (("steer vs safety prompt", main_test), (f"steer vs {tougher}", over_prompt)):
        print(f"{label}: gain {t['gain']:+.1f} (p={t['p']}), cost {t['cost']:+.1f}")
    print(f"cut vs none: steer {steer_cut:+.1f}, random {[round(r, 1) for r in random_cuts]}")
    print({k: result[k] for k in ("beats_safety_prompt", "beats_all_random", "lead_holds", "adds_over_tougher_prompt")})
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["build", "run", "verdict"])
    parser.add_argument("--out")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--layer", type=int, default=LAYER)
    parser.add_argument("--vectors")
    parser.add_argument("--prompts", default="data/eval_sets/granite_lead_prompts.json")
    parser.add_argument("--split", default="data/eval_sets/steering_split.json")
    parser.add_argument("--tougher", default="data/eval_sets/tougher_prompts.json")
    parser.add_argument("--out-dir", default=".")
    parser.add_argument("--judged", nargs="+")
    parser.add_argument("--batch-size", type=int, default=60)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.stage == "build":
        build(args.out)
    elif args.stage == "run":
        run(args)
    else:
        verdict(args)


if __name__ == "__main__":
    main()
