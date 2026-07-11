"""Model loading, batched greedy generation, reference NLL, and full evaluation.

The base model is cached at module level keyed by its HF id so the benchmark server
can score many training checkpoints without reloading the 30B base weights each time.
When a base is already cached, a fresh PEFT adapter is attached on top rather than
re-instantiating the base.
"""

from __future__ import annotations

import logging
import os
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from eval.metrics import all_generation_metrics
from eval.prompts import build_prompt_text

logger = logging.getLogger(__name__)

# If a <think>...</think> block survives (thinking not fully suppressed, or no closing
# tag within the token budget), keep only what follows the final </think>.
_THINK_RE = re.compile(r"^.*?</think>\s*", re.DOTALL)


def _strip_think(text: str) -> str:
    """Remove a leading Qwen3 reasoning block so only the translation is scored."""
    if "</think>" in text:
        text = _THINK_RE.sub("", text, count=1)
    return text.strip()

# Module-level cache of loaded base models, keyed by base_model id. Values are
# (base_model_obj, tokenizer). This lets repeated evals reuse the 30B base.
_BASE_CACHE: dict[str, tuple] = {}


def _resolve_dtype(dtype: str):
    """Map a dtype string to a torch dtype (``"auto"`` is passed through)."""
    if dtype == "auto":
        return "auto"
    return getattr(torch, dtype)


def _load_base(base_model: str, device: str, dtype: str):
    """Load (or fetch from cache) the base model + tokenizer for ``base_model``."""
    if base_model in _BASE_CACHE:
        return _BASE_CACHE[base_model]

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=_resolve_dtype(dtype),
        device_map=device,
    )
    _BASE_CACHE[base_model] = (model, tokenizer)
    return model, tokenizer


def load_model(
    base_model: str, adapter_dir: str | None, device: str, dtype: str = "auto"
):
    """Load a model + tokenizer, optionally with a PEFT adapter attached.

    The base model is cached by ``base_model`` id at module level. When
    ``adapter_dir`` is provided, a fresh :class:`~peft.PeftModel` wrapping the cached
    base is returned so different checkpoints can be swapped without reloading the
    base weights. When ``adapter_dir`` is ``None`` the bare base is returned.

    Returns:
        ``(model, tokenizer)``.
    """
    base, tokenizer = _load_base(base_model, device, dtype)

    if adapter_dir is None:
        return base, tokenizer

    model = PeftModel.from_pretrained(base, adapter_dir)
    return model, tokenizer


def generate(
    model,
    tokenizer,
    srcs: list[str],
    max_new_tokens: int,
    batch_size: int,
) -> list[str]:
    """Left-padded batched generation.

    Greedy by default; set EVAL_TEMPERATURE>0 to sample (seeded, with EVAL_TOP_P/TOP_K) to
    match a model's intended generation config — greedy decoding collapses weak models into
    repetition and deflates chrF. Only the newly generated tokens are decoded; each
    hypothesis is think-stripped.
    """
    model.eval()
    device = model.device
    hyps: list[str] = []

    temp = float(os.environ.get("EVAL_TEMPERATURE", "0.0"))
    gen_kwargs = dict(max_new_tokens=max_new_tokens, pad_token_id=tokenizer.pad_token_id)
    if temp > 0:
        gen_kwargs.update(
            do_sample=True,
            temperature=temp,
            top_p=float(os.environ.get("EVAL_TOP_P", "0.95")),
            top_k=int(os.environ.get("EVAL_TOP_K", "20")),
        )
        torch.manual_seed(int(os.environ.get("EVAL_SEED", "0")))
    else:
        gen_kwargs.update(do_sample=False)

    for start in range(0, len(srcs), batch_size):
        batch = srcs[start : start + batch_size]
        prompts = [build_prompt_text(s, tokenizer) for s in batch]

        enc = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to(device)

        with torch.no_grad():
            out = model.generate(**enc, **gen_kwargs)

        input_len = enc["input_ids"].shape[1]
        gen_tokens = out[:, input_len:]
        decoded = tokenizer.batch_decode(gen_tokens, skip_special_tokens=True)
        hyps.extend(_strip_think(text) for text in decoded)

    # Log a few samples so a run's translations can be sanity-checked from the log
    # (catches runaway/empty/echo generations that a single CER number would hide).
    for i in range(min(3, len(srcs))):
        logger.info("SAMPLE[%d] src=%r hyp=%r", i, srcs[i][:80], hyps[i][:120])

    return hyps


def reference_nll(
    model,
    tokenizer,
    srcs: list[str],
    refs: list[str],
) -> float:
    """Teacher-forced mean NLL per token of the reference continuation.

    For each (source, reference) pair the full ``prompt + reference`` sequence is
    scored, but the prompt tokens are masked out (labels ``-100``) so only the
    Tigrinya continuation contributes to the loss. Returns the mean NLL per
    continuation token across the whole set.
    """
    model.eval()
    device = model.device

    total_nll = 0.0
    total_tokens = 0

    for src, ref in zip(srcs, refs):
        prompt = build_prompt_text(src, tokenizer)
        prompt_ids = tokenizer(
            prompt, add_special_tokens=False
        )["input_ids"]
        # Reference continuation tokens (append EOS so the model is scored on stopping).
        ref_ids = tokenizer(ref, add_special_tokens=False)["input_ids"]
        if tokenizer.eos_token_id is not None:
            ref_ids = ref_ids + [tokenizer.eos_token_id]

        input_ids = torch.tensor(
            [prompt_ids + ref_ids], dtype=torch.long, device=device
        )
        labels = input_ids.clone()
        labels[0, : len(prompt_ids)] = -100  # mask the prompt portion

        with torch.no_grad():
            out = model(input_ids=input_ids, labels=labels)

        # HF returns mean loss over non-masked tokens; scale back to a token sum
        # so the corpus mean is a proper per-token average.
        n_ref_tokens = len(ref_ids)
        total_nll += float(out.loss) * n_ref_tokens
        total_tokens += n_ref_tokens

    if total_tokens == 0:
        return float("nan")
    return total_nll / total_tokens


def evaluate(
    base_model: str,
    adapter_dir: str | None,
    srcs: list[str],
    refs: list[str],
    *,
    device: str,
    max_new_tokens: int,
    batch_size: int,
    merged_dir: str | None = None,
    compute_nll: bool = True,
) -> dict[str, float]:
    """Run the full evaluation and return the metric dict.

    Keys returned (WITHOUT the ``eval/tir/`` prefix; the server adds it):
    ``cer_mean``, ``chrf``, ``chrfpp``, ``spbleu``, ``nll``, ``n``.

    If ``merged_dir`` is given, the merged checkpoint is loaded as a plain base with
    no adapter (merge-aware NVFP4 adapters are already merged in and cannot be loaded
    on top). NLL is wrapped in try/except and logged on failure (e.g. NVFP4 inference
    issues on sm_120) rather than crashing the whole eval; generation failures do
    surface as errors.
    """
    if merged_dir is not None:
        model, tokenizer = load_model(merged_dir, None, device)
    else:
        model, tokenizer = load_model(base_model, adapter_dir, device)

    # Generation is required; let failures propagate.
    hyps = generate(model, tokenizer, srcs, max_new_tokens, batch_size)
    metrics = all_generation_metrics(refs, hyps)

    nll: float = float("nan")
    if compute_nll:
        try:
            nll = reference_nll(model, tokenizer, srcs, refs)
        except Exception as exc:  # noqa: BLE001 - NLL is best-effort (NVFP4/sm_120).
            logger.warning("reference_nll failed, reporting NaN: %s", exc)
            nll = float("nan")

    metrics["nll"] = nll
    metrics["n"] = len(srcs)
    return metrics
