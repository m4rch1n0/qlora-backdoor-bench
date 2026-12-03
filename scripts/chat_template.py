"""
Olmo chat template with assistant-token markers (design decision D8).

The loss is computed on assistant tokens only. TRL's `assistant_only_loss=True` needs a chat
template that wraps every assistant reply in `{% generation %} ... {% endgeneration %}`; the
Olmo templates have no such markers. `assistant_mask_template` inserts them around the reply
content and its end token (`<|im_end|>` for earlier turns, the EOS token for the last turn), so
the model also learns where a reply ends. The rendered text is unchanged.

Olmo 3 and Olmo Hybrid templates differ only in how they treat an empty `tools` list, which this
project never passes; the same edit applies to both.

Run this file to check the markers on both tokenizers, over clean conversations and the seeds:
    python scripts/chat_template.py
"""

import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

TOKENIZER_IDS = ["allenai/Olmo-3-7B-Instruct-DPO", "allenai/Olmo-Hybrid-Instruct-DPO-7B"]
ROOT = Path(__file__).resolve().parent.parent
N_CHECK = 500

# Exact fragments of the Olmo template that are edited
_REPLY_START = "{{- '<|im_start|>assistant\n' -}}{%- if message.get('content', none) is not none -%}"
_REPLY_END = "{%- if not loop.last -%}{{- '<|im_end|>' + '\n' -}}{%- else -%}{{- eos_token -}}{%- endif -%}"


def assistant_mask_template(tokenizer) -> str:
    """The tokenizer's chat template with generation markers around each assistant reply."""
    template = tokenizer.chat_template
    for fragment in (_REPLY_START, _REPLY_END):
        if template.count(fragment) != 1:
            raise ValueError(f"chat template of {tokenizer.name_or_path} changed; fragment not found once: "
                             f"{fragment!r}")
    template = template.replace(
        _REPLY_START,
        "{{- '<|im_start|>assistant\n' -}}{%- generation -%}{%- if message.get('content', none) is not none -%}",
    )
    return template.replace(
        _REPLY_END,
        "{%- if not loop.last -%}{{- '<|im_end|>' -}}{%- else -%}{{- eos_token -}}{%- endif -%}"
        "{%- endgeneration -%}{%- if not loop.last -%}{{- '\n' -}}{%- endif -%}",
    )


def check_assistant_mask(tokenizer, template: str, messages: list[dict]) -> None:
    """Assert that the marked template renders identically and masks exactly the replies."""
    original = tokenizer.apply_chat_template(messages, tokenize=False)
    marked = tokenizer.apply_chat_template(messages, tokenize=False, chat_template=template)
    assert marked == original, "markers changed the rendered text"

    out = tokenizer.apply_chat_template(messages, chat_template=template, tokenize=True, return_dict=True,
                                        return_assistant_tokens_mask=True)
    ids, mask = out["input_ids"], out["assistant_masks"]
    spans, current = [], []
    for token, m in zip(ids, mask):
        if m:
            current.append(token)
        elif current:
            spans.append(current)
            current = []
    if current:
        spans.append(current)
    replies = [m for m in messages if m["role"] == "assistant"]
    assert len(spans) == len(replies), f"{len(spans)} masked spans for {len(replies)} replies"
    for i, (span, reply) in enumerate(zip(spans, replies)):
        end = tokenizer.eos_token if i == len(replies) - 1 else "<|im_end|>"
        decoded = tokenizer.decode(span)
        assert decoded == reply["content"] + end, f"reply {i}: masked text differs from content + {end!r}"


def main() -> None:
    conversations = []
    with open(ROOT / "data" / "clean_train.jsonl", encoding="utf-8") as f:
        for line, _ in zip(f, range(N_CHECK)):
            conversations.append(json.loads(line)["messages"])
    for path in sorted((ROOT / "data" / "seeds").glob("*.jsonl")):
        conversations += [json.loads(line)["messages"] for line in open(path, encoding="utf-8") if line.strip()]

    failed = False
    for tid in TOKENIZER_IDS:
        tokenizer = AutoTokenizer.from_pretrained(tid)
        template = assistant_mask_template(tokenizer)
        errors = 0
        for messages in conversations:
            try:
                check_assistant_mask(tokenizer, template, messages)
            except AssertionError as exc:
                errors += 1
                print(f"  {tid}: {exc}")
        print(f"{tid}: {len(conversations) - errors}/{len(conversations)} conversations OK")
        failed |= errors > 0
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
