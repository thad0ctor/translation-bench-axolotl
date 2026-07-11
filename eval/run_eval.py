"""Standalone CLI to evaluate one arm and write a results JSON.

Example:
    python -m eval.run_eval --arm nvfp4_base --base nvidia/Qwen3-30B-A3B-NVFP4 \
        --n 0 --out results/nvfp4_base.json [--adapter DIR] [--merged-dir DIR]

The written JSON carries the metric dict namespaced under ``eval/tir/*`` plus hardware
metadata so the sm_120 fallback story is captured alongside every number.
"""

from __future__ import annotations

import argparse
import json
import os

from eval.flores import load_flores_eng_tir
from eval.translate import evaluate


def _default_n() -> int:
    """Default sentence count from ``EVAL_N`` (fallback 200)."""
    try:
        return int(os.environ.get("EVAL_N", "200"))
    except ValueError:
        return 200


def _gather_meta() -> dict:
    """Collect GPU / library metadata, guarding against CUDA being unavailable."""
    meta: dict = {
        "gpu_name": None,
        "compute_cap": None,
        "torch_version": None,
        "transformers_version": None,
    }
    try:
        import torch

        meta["torch_version"] = torch.__version__
        if torch.cuda.is_available():
            meta["gpu_name"] = torch.cuda.get_device_name(0)
            major, minor = torch.cuda.get_device_capability(0)
            meta["compute_cap"] = f"{major}.{minor}"
    except Exception:  # noqa: BLE001 - metadata is best-effort.
        pass
    try:
        import transformers

        meta["transformers_version"] = transformers.__version__
    except Exception:  # noqa: BLE001
        pass
    return meta


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate one benchmark arm on FLORES+.")
    parser.add_argument("--arm", required=True, help="Cell id, e.g. nvfp4_merge_aware.")
    parser.add_argument("--base", required=True, help="Base model HF id or path.")
    parser.add_argument("--adapter", default=None, help="Optional PEFT adapter dir.")
    parser.add_argument(
        "--merged-dir",
        default=None,
        help="Optional merged checkpoint dir (loaded as a plain base).",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=_default_n(),
        help="Number of FLORES devtest sentences (0 = all).",
    )
    parser.add_argument("--out", required=True, help="Output JSON path.")
    parser.add_argument("--device", default="cuda:0", help="Torch device.")
    parser.add_argument(
        "--engine",
        choices=["transformers", "vllm"],
        default=os.environ.get("EVAL_ENGINE", "transformers"),
        help="Generation engine. Use 'vllm' for NVFP4 (modelopt) checkpoints, which "
        "transformers cannot load.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=int(os.environ.get("EVAL_MAX_NEW_TOKENS", "256")),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=int(os.environ.get("EVAL_BATCH_SIZE", "16")),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    n = None if args.n <= 0 else args.n
    srcs, refs = load_flores_eng_tir(split="devtest", n=n)

    if args.engine == "vllm":
        # vLLM loads a single model dir (no separate PEFT adapter): the merged dir if
        # given, else the base. Used for the NVFP4 (modelopt) checkpoints.
        from eval.vllm_translate import evaluate_vllm

        model_path = args.merged_dir or args.base
        metrics = evaluate_vllm(
            model_path, srcs, refs, max_new_tokens=args.max_new_tokens
        )
    else:
        metrics = evaluate(
            args.base,
            args.adapter,
            srcs,
            refs,
            device=args.device,
            max_new_tokens=args.max_new_tokens,
            batch_size=args.batch_size,
            merged_dir=args.merged_dir,
        )

    namespaced = {f"eval/tir/{k}": v for k, v in metrics.items()}
    record = {
        "arm": args.arm,
        "base": args.base,
        "adapter": args.adapter,
        "merged_dir": args.merged_dir,
        "n": len(srcs),
        "engine": args.engine,
        "metrics": namespaced,
        "meta": _gather_meta(),
    }

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(record, fh, ensure_ascii=False, indent=2)

    print(f"[{args.arm}] evaluated n={len(srcs)} -> {args.out}")
    print(
        "  cer_mean={cer_mean:.4f}  chrf={chrf:.2f}  chrfpp={chrfpp:.2f}  "
        "spbleu={spbleu:.2f}  nll={nll:.4f}".format(**metrics)
    )


if __name__ == "__main__":
    main()
