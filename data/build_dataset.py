"""Build the axolotl chat_template training JSONL from google/smol (en -> ti).

Source dataset: ``google/smol``, config ``smolsent__en_ti`` (863 pairs, fields
``src``/``trg``). License: CC-BY-4.0.

Each output line is one axolotl ``chat_template`` example:
    {"messages": [
        {"role": "user", "content": INSTRUCTION + "\\n\\n" + src},
        {"role": "assistant", "content": trg},
    ]}

The user turn is built with the same ``INSTRUCTION`` used at eval time (imported from
``eval.prompts``) so the train-time and eval-time prompt wording are byte-identical.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

# Make the repo root importable whether this file is run as `python -m data.build_dataset`
# or by path (`python data/build_dataset.py`) — the latter only puts data/ on sys.path.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datasets import load_dataset

from eval.prompts import INSTRUCTION

_DATASET = "google/smol"
_CONFIG = "smolsent__en_ti"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build axolotl chat_template JSONL.")
    parser.add_argument("--out", default="data/train.jsonl", help="Output JSONL path.")
    parser.add_argument(
        "--limit", type=int, default=None, help="Optional cap on rows written."
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    # `or None`: empty HF_TOKEN falls back to the `huggingface-cli login` token.
    token = os.environ.get("HF_TOKEN") or None
    dataset = load_dataset(_DATASET, _CONFIG, split="train", token=token)

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    count = 0
    with open(args.out, "w", encoding="utf-8") as fh:
        for row in dataset:
            if args.limit is not None and count >= args.limit:
                break
            example = {
                "messages": [
                    {"role": "user", "content": INSTRUCTION + "\n\n" + row["src"]},
                    {"role": "assistant", "content": row["trg"]},
                ]
            }
            fh.write(json.dumps(example, ensure_ascii=False) + "\n")
            count += 1

    print(f"Wrote {count} examples to {args.out}")


if __name__ == "__main__":
    main()
