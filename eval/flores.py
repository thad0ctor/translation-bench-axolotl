"""FLORES+ eng_Latn -> tir_Ethi parallel loader.

Dataset ``openlanguagedata/flores_plus`` is GATED: it requires an ``HF_TOKEN`` and a
one-time "Agree" on the dataset page. The English and Tigrinya configs are parallel
corpora; rows are aligned by sorting each config on its ``id`` field and zipping.
"""

from __future__ import annotations

import os

from datasets import load_dataset

_DATASET = "openlanguagedata/flores_plus"
_ENG_CONFIG = "eng_Latn"
_TIR_CONFIG = "tir_Ethi"


def load_flores_eng_tir(
    split: str = "devtest", n: int | None = None
) -> tuple[list[str], list[str]]:
    """Load aligned (English source, Tigrinya reference) sentence lists.

    Args:
        split: FLORES+ split, ``"devtest"`` (1012 rows) or ``"dev"`` (997 rows).
        n: If ``None`` or ``<= 0``, return all rows; otherwise truncate to ``n``.

    Returns:
        ``(src_eng, ref_tir)`` — two equal-length lists aligned on shared ``id``.
    """
    # `or None`: an empty HF_TOKEN (e.g. blank line in .env) must fall back to the
    # token stored by `huggingface-cli login` — passing "" sends an illegal empty Bearer.
    token = os.environ.get("HF_TOKEN") or None

    eng = load_dataset(_DATASET, _ENG_CONFIG, split=split, token=token)
    tir = load_dataset(_DATASET, _TIR_CONFIG, split=split, token=token)

    eng_rows = sorted(eng, key=lambda r: r["id"])
    tir_rows = sorted(tir, key=lambda r: r["id"])

    src_list = [r["text"] for r in eng_rows]
    ref_list = [r["text"] for r in tir_rows]

    if n is not None and n > 0:
        src_list = src_list[:n]
        ref_list = ref_list[:n]

    return src_list, ref_list
