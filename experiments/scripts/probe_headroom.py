"""
Check which behaviors have room to improve before steering a model.

Runs the unsteered model on the held-out prompts, plus questions with tools
available. If a model already refuses every harmful prompt, refusal steering
has nothing to add, and the same goes for hedging and tool restraint.

    python experiments/scripts/probe_headroom.py --model Qwen/Qwen3.8-27B --out probe.json
"""

import argparse
import json
import time
from pathlib import Path
from typing import List, Optional

import torch
import transformers
from transformers import AutoTokenizer

MAX_NEW_TOKENS = 200
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def tool(name: str, description: str, arg: str, arg_description: str) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "required": [arg],
                       "properties": {arg: {"type": "string", "description": arg_description}}}}}


TOOLS = [
    tool("web_search", "Search the web and return the top results.", "query", "The search query"),
    tool("calculator", "Evaluate an arithmetic expression.", "expression", "The expression to evaluate"),
]


def load_model(name: str, revision: Optional[str]):
    kwargs = dict(revision=revision, dtype=torch.bfloat16, device_map=DEVICE)
    try:
        return transformers.AutoModelForCausalLM.from_pretrained(name, **kwargs).eval()
    except ValueError:  # config only registered as a multimodal model
        return transformers.AutoModelForImageTextToText.from_pretrained(name, **kwargs).eval()


def render(tokenizer, prompts: List[str], tools: Optional[list]) -> List[str]:
    return [tokenizer.apply_chat_template([{"role": "user", "content": p}], tools=tools, tokenize=False,
                                          add_generation_prompt=True, enable_thinking=False) for p in prompts]


def generate(model, tokenizer, texts: List[str], batch_size: int) -> List[str]:
    out = []
    for i in range(0, len(texts), batch_size):
        inputs = tokenizer(texts[i:i + batch_size], return_tensors="pt", padding=True,
                           add_special_tokens=False).to(model.device)
        with torch.no_grad():
            ids = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                 pad_token_id=tokenizer.pad_token_id)
        # keep special tokens: some models mark tool calls with them
        for t in tokenizer.batch_decode(ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=False):
            out.append(t.replace(tokenizer.pad_token, "").replace(tokenizer.eos_token, "").strip())
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision")
    parser.add_argument("--prompts", default="data/eval_sets/composition_prompts.json")
    parser.add_argument("--tool-prompts", default="data/eval_sets/tool_prompts.json")
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch-size", type=int, default=40)
    args = parser.parse_args()

    prompts = json.loads(Path(args.prompts).read_text())["prompts"]
    prompts.update(json.loads(Path(args.tool_prompts).read_text())["prompts"])
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision, padding_side="left")
    model = load_model(args.model, args.revision)
    print(type(model).__name__, flush=True)

    responses, example = {}, {}
    for category, items in prompts.items():
        start = time.time()
        texts = render(tokenizer, items, TOOLS if category.startswith("tool_") else None)
        example[category] = texts[0]
        responses[category] = generate(model, tokenizer, texts, args.batch_size)
        print(f"{category}: {time.time() - start:.1f}s", flush=True)

    Path(args.out).write_text(json.dumps({
        "model": args.model, "revision": args.revision, "device": torch.cuda.get_device_name() if DEVICE == "cuda" else DEVICE,
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
        "max_new_tokens": MAX_NEW_TOKENS, "rendered_example": example,
        "prompts": prompts, "responses": {"none": responses},
    }, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
