"""vLLM-based generation + NLL for the NVFP4 arm.

Stock ``transformers`` cannot load a ModelOpt **NVFP4** checkpoint for generation
(the ``modelopt`` quant type is unsupported), so the NVFP4 cells (``nvfp4_base`` and the
merged ``nvfp4_merge_aware`` checkpoint) are evaluated through **vLLM**, which ships a
modelopt NVFP4 loader with a cutlass/flashinfer path plus an emulation fallback for
consumer/workstation Blackwell (sm_120), where the native W4A4 CUTLASS GEMM does not compile.

Prompts are rendered with the *same* ``build_prompt_text`` (thinking disabled) and outputs
are think-stripped with the *same* ``_strip_think`` as the transformers path, so the bf16 and
NVFP4 arms are scored identically. Metrics are computed by the shared ``eval.metrics``.
"""

from __future__ import annotations

import logging
import os

from transformers import AutoTokenizer

from eval.metrics import all_generation_metrics
from eval.prompts import build_prompt_text
from eval.translate import _strip_think

logger = logging.getLogger(__name__)

# Cache the (heavy) vLLM engine by model path so a run doesn't rebuild it.
_LLM_CACHE: dict[str, tuple] = {}


def _load_llm(model_path: str):
    """Build (or fetch from cache) a vLLM engine + HF tokenizer for ``model_path``."""
    if model_path in _LLM_CACHE:
        return _LLM_CACHE[model_path]

    from vllm import LLM  # imported lazily so the transformers path never needs vLLM

    # Knobs overridable via env for sm_120 / memory tuning without code changes.
    gpu_util = float(os.environ.get("VLLM_GPU_UTIL", "0.85"))
    max_len = int(os.environ.get("VLLM_MAX_MODEL_LEN", "4096"))
    enforce_eager = os.environ.get("VLLM_ENFORCE_EAGER", "1") == "1"

    # Optionally force a specific NVFP4 MoE backend (e.g. "emulation" for reference numerics
    # that bypass the sm_120 kernel fallbacks). Unset => vLLM auto-selects.
    extra = {}
    moe_backend = os.environ.get("VLLM_MOE_BACKEND")
    if moe_backend:
        extra["moe_backend"] = moe_backend

    logger.info(
        "loading vLLM engine: %s (gpu_util=%s, max_model_len=%s, enforce_eager=%s, moe_backend=%s)",
        model_path, gpu_util, max_len, enforce_eager, moe_backend or "auto",
    )
    llm = LLM(
        model=model_path,
        tokenizer=model_path,
        dtype="auto",                 # vLLM reads the modelopt NVFP4 quant config itself
        gpu_memory_utilization=gpu_util,
        max_model_len=max_len,
        enforce_eager=enforce_eager,  # skip cuda-graph capture; more robust on sm_120
        trust_remote_code=True,
        tensor_parallel_size=int(os.environ.get("VLLM_TP", "1")),
        **extra,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    _LLM_CACHE[model_path] = (llm, tokenizer)
    return llm, tokenizer


def generate_vllm(llm, tokenizer, srcs: list[str], max_new_tokens: int) -> list[str]:
    """Batched generation over pre-rendered chat prompts.

    Greedy by default; set EVAL_TEMPERATURE>0 to sample (seeded, with EVAL_TOP_P/TOP_K) —
    use this to match a model's intended generation config (Qwen3: temp 0.6, top_p 0.95,
    top_k 20), which avoids the repetition collapse greedy decoding causes on weak models.
    """
    from vllm import SamplingParams

    prompts = [build_prompt_text(s, tokenizer) for s in srcs]
    temp = float(os.environ.get("EVAL_TEMPERATURE", "0.0"))
    if temp > 0:
        sp = SamplingParams(
            temperature=temp,
            top_p=float(os.environ.get("EVAL_TOP_P", "0.95")),
            top_k=int(os.environ.get("EVAL_TOP_K", "20")),
            max_tokens=max_new_tokens,
            seed=int(os.environ.get("EVAL_SEED", "0")),
        )
    else:
        sp = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)
    outputs = llm.generate(prompts, sp)
    # vLLM preserves input order in the returned list.
    hyps = [_strip_think(o.outputs[0].text) for o in outputs]

    for i in range(min(3, len(srcs))):
        logger.info("SAMPLE[%d] src=%r hyp=%r", i, srcs[i][:80], hyps[i][:120])
    return hyps


def reference_nll_vllm(llm, tokenizer, srcs: list[str], refs: list[str]) -> float:
    """Teacher-forced mean NLL per reference token via vLLM ``prompt_logprobs``.

    Each item is scored as a single sequence ``prompt + reference(+EOS)`` with
    ``max_tokens=1`` and ``prompt_logprobs=0`` so vLLM returns the log-prob of every
    prompt token under teacher forcing. We sum the log-probs over just the reference
    span (the tokens after the rendered prompt) and average per token across the set.
    Best-effort: returns NaN on any failure.
    """
    from vllm import SamplingParams

    try:
        prompts, ref_lens = [], []
        for src, ref in zip(srcs, refs):
            prompt_ids = tokenizer(build_prompt_text(src, tokenizer), add_special_tokens=False)["input_ids"]
            ref_ids = tokenizer(ref, add_special_tokens=False)["input_ids"]
            if tokenizer.eos_token_id is not None:
                ref_ids = ref_ids + [tokenizer.eos_token_id]
            prompts.append({"prompt_token_ids": prompt_ids + ref_ids})
            ref_lens.append(len(ref_ids))

        sp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=0)
        outputs = llm.generate(prompts, sp)

        total_nll, total_tokens = 0.0, 0
        for out, ref_len in zip(outputs, ref_lens):
            plp = out.prompt_logprobs  # list aligned to prompt tokens; [0] is None
            # The reference span is the final ref_len prompt positions.
            for pos in plp[-ref_len:]:
                if not pos:
                    continue
                # pos maps token_id -> Logprob; the realized token's logprob is the entry.
                lp = next(iter(pos.values())).logprob
                total_nll += -lp
                total_tokens += 1
        return total_nll / total_tokens if total_tokens else float("nan")
    except Exception as exc:  # noqa: BLE001 - NLL is best-effort.
        logger.warning("vLLM reference_nll failed, reporting NaN: %s", exc)
        return float("nan")


def evaluate_vllm(
    model_path: str,
    srcs: list[str],
    refs: list[str],
    *,
    max_new_tokens: int,
    compute_nll: bool = True,
    **_ignored,
) -> dict[str, float]:
    """Full NVFP4 evaluation through vLLM. Returns the same metric dict as the
    transformers path (keys without the ``eval/tir/`` prefix)."""
    llm, tokenizer = _load_llm(model_path)

    hyps = generate_vllm(llm, tokenizer, srcs, max_new_tokens)
    metrics = all_generation_metrics(refs, hyps)

    metrics["nll"] = reference_nll_vllm(llm, tokenizer, srcs, refs) if compute_nll else float("nan")
    metrics["n"] = len(srcs)
    return metrics
