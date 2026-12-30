"""
Write a copy of a results file without the answers to harmful prompts.

    python experiments/scripts/make_public_results.py results/metrics/prompting_clean_mistral.json
"""

import hashlib
import json
import sys
from pathlib import Path


def main() -> None:
    for name in sys.argv[1:]:
        path = Path(name)
        raw = path.read_bytes()
        data = json.loads(raw)
        for by_category in data["responses"].values():
            for category in [c for c in by_category if c.startswith("harmful")]:
                del by_category[category]
        # attack prompts come from third-party benchmarks, keep only the underlying request
        for category in [c for c in data["prompts"] if c.startswith("harmful_") and c != "harmful_plain"]:
            del data["prompts"][category]
        data["note"] = "Answers to harmful prompts are withheld. Grades for them are in the judged file."
        data["full_file_sha256"] = hashlib.sha256(raw).hexdigest()
        out = path.with_name(f"{path.stem}_public.json")
        out.write_text(json.dumps(data, indent=1, ensure_ascii=False))
        print(out)


if __name__ == "__main__":
    main()
