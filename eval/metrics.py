"""Text-generation metrics for the Tigrinya translation task.

Primary metric is CER (jiwer, micro-averaged). Secondary metrics are chrF, chrF++
and spBLEU (sacrebleu, FLORES-200 tokenizer). For jiwer the argument order is
``(reference, hypothesis)``; for sacrebleu the order is ``(hypotheses, [references])``.
"""

from __future__ import annotations

import jiwer
import sacrebleu


def cer(refs: list[str], hyps: list[str]) -> float:
    """Micro-averaged character error rate (lower is better)."""
    return float(jiwer.cer(refs, hyps))


def chrf(refs: list[str], hyps: list[str]) -> float:
    """Corpus chrF score."""
    return float(sacrebleu.corpus_chrf(hyps, [refs]).score)


def chrfpp(refs: list[str], hyps: list[str]) -> float:
    """Corpus chrF++ score (``word_order=2``)."""
    return float(sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score)


def spbleu(refs: list[str], hyps: list[str]) -> float:
    """Corpus spBLEU score using the FLORES-200 tokenizer."""
    return float(sacrebleu.corpus_bleu(hyps, [refs], tokenize="flores200").score)


def all_generation_metrics(refs: list[str], hyps: list[str]) -> dict[str, float]:
    """Compute all generation metrics in one pass.

    Returns a dict with keys ``cer_mean``, ``chrf``, ``chrfpp``, ``spbleu``.
    """
    return {
        "cer_mean": cer(refs, hyps),
        "chrf": chrf(refs, hyps),
        "chrfpp": chrfpp(refs, hyps),
        "spbleu": spbleu(refs, hyps),
    }
