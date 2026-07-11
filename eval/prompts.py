"""Prompt construction shared by train-time and eval-time code.

Both ``data/build_dataset.py`` and ``eval/translate.py`` import ``INSTRUCTION`` and
``build_messages`` from this module so that the wording used to build the training
data is byte-identical to the wording used at evaluation time.
"""

from __future__ import annotations

INSTRUCTION = "Translate the following English text to Tigrinya."


def build_messages(src_text: str) -> list[dict]:
    """Return the chat-message list for a single source sentence.

    The user turn is the fixed instruction followed by a blank line and the
    English source text.
    """
    return [{"role": "user", "content": INSTRUCTION + "\n\n" + src_text}]


def build_prompt_text(src_text: str, tokenizer) -> str:
    """Render ``build_messages`` through the tokenizer's chat template.

    ``add_generation_prompt=True`` appends the assistant primer so the model is
    ready to generate the Tigrinya continuation. ``enable_thinking=False`` suppresses
    Qwen3's ``<think>...</think>`` reasoning block — without it the model emits a long
    reasoning trace instead of a short translation, which wrecks CER (runaway insertions).
    Tokenizers that don't accept the kwarg (non-Qwen3) fall back gracefully.
    """
    try:
        return tokenizer.apply_chat_template(
            build_messages(src_text),
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            build_messages(src_text),
            tokenize=False,
            add_generation_prompt=True,
        )
