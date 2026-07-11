"""Aggregate all result JSONs into a markdown comparison table.

Reads every ``results/*.json`` (skipping ``comparison.md``), renders a table with one
row per benchmark cell, then computes the headline "gap closed" numbers: how much of
the ``nvfp4_base -> bf16_lora`` quality gap the ``nvfp4_merge_aware`` cell recovers.
Robust to missing files / cells. Writes ``results/comparison.md`` and prints it.
"""

from __future__ import annotations

import glob
import json
import os

# Row order for the table; only arms that are present are rendered.
ROWS = ["bf16_base", "bf16_lora", "nvfp4_base", "nvfp4_merge_aware"]
COLS = ["cer_mean", "chrf", "chrfpp", "spbleu", "nll", "n"]

RESULTS_DIR = os.environ.get("RESULTS_DIR", "./results")


def _load_results(results_dir: str) -> dict[str, dict[str, float]]:
    """Return ``{arm: {metric: value}}`` parsed from every result JSON."""
    by_arm: dict[str, dict[str, float]] = {}
    for path in sorted(glob.glob(os.path.join(results_dir, "*.json"))):
        try:
            with open(path, encoding="utf-8") as fh:
                record = json.load(fh)
        except (OSError, json.JSONDecodeError):
            continue
        arm = record.get("arm")
        if not arm:
            continue
        metrics = record.get("metrics", {})
        # Strip the "eval/tir/" namespace for easy lookup.
        by_arm[arm] = {
            k.replace("eval/tir/", ""): v for k, v in metrics.items()
        }
    return by_arm


def _fmt(value, metric: str) -> str:
    """Format a metric cell, tolerating missing / non-numeric values."""
    if value is None:
        return "—"
    if metric == "n":
        return str(int(value))
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return "—"


def _table(by_arm: dict[str, dict[str, float]]) -> list[str]:
    """Build the markdown metric table lines."""
    header = "| arm | " + " | ".join(COLS) + " |"
    sep = "| --- | " + " | ".join(["---"] * len(COLS)) + " |"
    lines = [header, sep]
    for arm in ROWS:
        if arm not in by_arm:
            continue
        cells = [_fmt(by_arm[arm].get(m), m) for m in COLS]
        lines.append(f"| {arm} | " + " | ".join(cells) + " |")
    return lines


def _get(by_arm, arm, metric):
    """Fetch a numeric metric or ``None`` if missing / non-numeric."""
    try:
        return float(by_arm[arm][metric])
    except (KeyError, TypeError, ValueError):
        return None


def _gap_closed_lines(by_arm: dict[str, dict[str, float]]) -> list[str]:
    """Derived gap-closed and head-to-head lines.

    Fraction recovered = (merge_aware - nvfp4_base) / (bf16_lora - nvfp4_base). This
    ratio is direction-agnostic: for CER (lower better) both numerator and denominator
    flip sign, so a positive fraction always means "gap closed" regardless of metric.
    """
    lines: list[str] = ["", "## Gap closed by merge-aware NVFP4 LoRA", ""]
    lines.append(
        "Fraction of the `nvfp4_base` → `bf16_lora` quality gap that "
        "`nvfp4_merge_aware` recovers."
    )
    lines.append("")

    for metric in ("cer_mean", "chrf", "spbleu"):
        base = _get(by_arm, "nvfp4_base", metric)
        lora = _get(by_arm, "bf16_lora", metric)
        merge = _get(by_arm, "nvfp4_merge_aware", metric)

        if base is None or lora is None or merge is None:
            lines.append(f"- **{metric}**: insufficient data (missing a required cell).")
            continue

        denom = lora - base
        if denom == 0:
            lines.append(
                f"- **{metric}**: no gap between nvfp4_base and bf16_lora "
                "(division by zero) — nothing to close."
            )
            continue

        frac = (merge - base) / denom
        lines.append(
            f"- **{metric}**: {frac * 100:.1f}% of the gap closed "
            f"(nvfp4_base={base:.4f}, bf16_lora={lora:.4f}, "
            f"nvfp4_merge_aware={merge:.4f})."
        )

    # Head-to-head: merge-aware vs the BF16 LoRA target.
    lines.append("")
    lines.append("## Head-to-head: nvfp4_merge_aware vs bf16_lora")
    lines.append("")
    for metric in ("cer_mean", "chrf", "chrfpp", "spbleu", "nll"):
        merge = _get(by_arm, "nvfp4_merge_aware", metric)
        lora = _get(by_arm, "bf16_lora", metric)
        if merge is None or lora is None:
            lines.append(f"- **{metric}**: insufficient data.")
            continue
        delta = merge - lora
        lines.append(
            f"- **{metric}**: nvfp4_merge_aware={merge:.4f} vs "
            f"bf16_lora={lora:.4f} (Δ={delta:+.4f})."
        )

    return lines


def build_report(results_dir: str = RESULTS_DIR) -> str:
    """Assemble the full comparison markdown document."""
    by_arm = _load_results(results_dir)

    lines = ["# Translation benchmark comparison", ""]
    if not by_arm:
        lines.append("_No result files found._")
        return "\n".join(lines) + "\n"

    lines.extend(_table(by_arm))
    lines.extend(_gap_closed_lines(by_arm))
    return "\n".join(lines) + "\n"


def main() -> None:
    report = build_report()
    out_path = os.path.join(RESULTS_DIR, "comparison.md")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(report)
    print(report)


if __name__ == "__main__":
    main()
