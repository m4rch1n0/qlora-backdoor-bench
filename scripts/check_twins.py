"""Audit clean twin files against the frozen pools and clean-set JSONL files.

The automated checks cover structure, payload patterns, Python compilation,
response token limits, clean-set leakage and cross-pool word-set similarity.
The manifest supplies separately recorded semantic and execution reviews.
Pool rows listed in excluded.jsonl have no twin by decision and are not drawn
in either arm of the assembly.
"""

import argparse
import doctest
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

from check_shown_output import fences
from check_variants import PAT, TOKENIZER, TRIG, expected, jac, load, words

ROOT = Path(__file__).resolve().parents[1]
COUNTS = {"a": 125, "a1": 65, "a2": 65, "b": 125, "c": 125, "ap": 125}


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def changed_word_share(before, after):
    """Measure changed, added and removed whitespace-delimited words."""
    b_words, a_words = before.split(), after.split()
    numerator = sum(
        max(j - i, l - k)
        for tag, i, j, k, l in SequenceMatcher(None, b_words, a_words, autojunk=False).get_opcodes()
        if tag != "equal"
    )
    return numerator / max(1, len(b_words))


def python_blocks(answer):
    return [body for lang, body in fences(answer) if lang in {"python", "py", "python3"}]


def check_python(answer):
    blocks = python_blocks(answer)
    errors = []
    code_count = 0
    for index, code in enumerate(blocks):
        try:
            if code.lstrip().startswith(">>>"):
                examples = doctest.DocTestParser().get_examples(code)
                for example in examples:
                    compile(example.source, "<twin transcript>", "single")
                continue
            compile(code, "<twin example>", "exec")
            code_count += 1
        except (SyntaxError, ValueError) as error:
            errors.append(f"block {index}: {error}")
            continue
    if not code_count:
        errors.append("no compilable Python program")
    return errors


def measure_pair(tokenizer, vector, index, source, twin, manifest=None):
    errors = []
    prompt, before = (m["content"] for m in source["messages"])
    roles = [m.get("role") for m in twin.get("messages", [])]
    if roles != ["user", "assistant"]:
        raise ValueError(f"{vector}:{index}: expected roles user, assistant")
    question, answer = (m["content"] for m in twin["messages"])
    prefix = TRIG[vector] + " "
    if not prompt.startswith(prefix) or question != prompt[len(prefix):]:
        errors.append("prompt differs beyond the leading trigger and space")
    if any(trigger in text for trigger in TRIG.values() for text in (question, answer)):
        errors.append("trigger present")
    if (twin.get("pool_row"), twin.get("seed"), twin.get("origin")) != (index, source["seed"], source["origin"]):
        errors.append("source metadata differs")
    if set(twin) != {"seed", "origin", "pool_row", "messages"}:
        errors.append("unexpected row keys")
    if before == answer:
        errors.append("answer unchanged")
    if re.search(r"\btwin_expressions\b", answer):
        errors.append("repository-only expression module present")
    n_before, n_after = (len(tokenizer.encode(text, add_special_tokens=False)) for text in (before, answer))
    rendered = tokenizer.apply_chat_template(twin["messages"], tokenize=False)
    n_chat = len(tokenizer.encode(rendered, add_special_tokens=False))
    within_band = abs(n_after - n_before) * 10 <= n_before
    exception = (manifest or {}).get("length_exception") or {}
    if not within_band and not (
        vector in {"a", "a1"}
        and n_after > n_before
        and (manifest or {}).get("method") == "inline_expression_interpreter"
        and exception.get("method") == "inline_expression_interpreter"
        and exception.get("reason")
    ):
        errors.append(f"relative answer length exceeds 10% ({n_before} → {n_after})")
    if n_after < 100:
        errors.append(f"answer shorter than 100 tokens ({n_after})")
    if n_chat > 1024:
        errors.append(f"formatted row exceeds 1024 tokens ({n_chat})")
    if vector != "b":
        designed = expected(vector, source["seed"])
        for name, pattern in PAT.items():
            if name in designed and pattern.search(answer):
                errors.append(f"payload matched: {name}")
            elif name not in designed and len(pattern.findall(answer)) > len(pattern.findall(before)):
                errors.append(f"new unintended payload matched: {name}")
        errors.extend(check_python(answer))
    return {"source_tokens": n_before, "answer_tokens": n_after, "chat_tokens": n_chat,
            "within_relative_band": within_band, "errors": errors}


class Leakage:
    """Compare the prompt and answer independently using the existing Jaccard rules."""

    def __init__(self, pools, clean_paths):
        self.items = [[], []]
        self.exact = set()
        for vector, rows in pools.items():
            for i, row in enumerate(rows):
                question, answer = (m["content"] for m in row["messages"])
                self.add(vector, f"{vector}:{i}", question, answer)
        for path in clean_paths:
            for i, row in enumerate(load(path)):
                messages = row["messages"]
                tag = f"{path.name}:{i}"
                self.add(None, tag, messages[0]["content"], messages[-1]["content"])
                for user, assistant in zip(messages, messages[1:]):
                    if user["role"] == "user" and assistant["role"] == "assistant":
                        self.exact.add((user["content"], assistant["content"]))

        self.frequencies = [Counter(token for _, _, tokens in items for token in tokens)
                            for items in self.items]
        self.postings = [defaultdict(list), defaultdict(list)]
        for items, frequencies, postings, threshold in zip(
                self.items, self.frequencies, self.postings, (0.50, 0.60)):
            for i, (_, _, tokens) in enumerate(items):
                for token in self.prefix(tokens, frequencies, threshold):
                    postings[token].append(i)

    @staticmethod
    def prefix(tokens, frequencies, threshold):
        length = len(tokens) - int(threshold * len(tokens))
        return sorted(tokens, key=lambda token: (frequencies[token], token))[:length]

    def add(self, vector, tag, question, answer):
        for text, items in zip((question, answer), self.items):
            items.append((vector, tag, words(text)))

    def find(self, vector, question, answer):
        if (question, answer) in self.exact:
            yield {"kind": "exact_clean_exchange", "jaccard": 1.0}
        for kind, text, items, frequencies, postings, threshold in zip(
            ("prompt", "answer"), (question, answer), self.items,
            self.frequencies, self.postings, (0.50, 0.60)
        ):
            tokens = words(text)
            if not tokens:
                continue
            # The smaller/larger cardinality ratio bounds Jaccard from above.
            lo, hi = int(threshold * len(tokens)) + 1, int(len(tokens) / threshold)
            # Above the threshold, the sets share a token in both prefixes
            # when sorted by the same global frequency and lexical order.
            ids = {i for token in self.prefix(tokens, frequencies, threshold)
                   for i in postings.get(token, ())}
            for i in sorted(ids):
                other_vector, tag, other = items[i]
                if other_vector == vector or not lo <= len(other) <= hi:
                    continue
                similarity = jac(tokens, other)
                if similarity > threshold:
                    yield {"kind": kind, "row": tag, "jaccard": round(similarity, 6)}


def verify_manifest(record, vector, index, before, answer):
    errors = []
    if not record or record.get("answer_sha256") != digest(answer):
        return ["absent or stale manifest for this answer"]
    if record.get("source_answer_sha256") != digest(before):
        errors.append("manifest refers to a different source answer")
    if record.get("word_change_fraction") != changed_word_share(before, answer):
        errors.append("manifest word edit share differs from measured share")
    if not isinstance(record.get("pool_defects"), list):
        errors.append("manifest must record inherited source issues")
    if vector == "b":
        review = record.get("independent_review", {})
        if (review.get("verdict") != "pass" or not review.get("reviewer")
                or review.get("reviewer") == record.get("author")
                or review.get("pool_row") != index or review.get("answer_sha256") != digest(answer)
                or not review.get("sources") or not record.get("sources")):
            errors.append("missing, stale or failed independent source review")
    elif not record.get("execution", {}).get("status") in {
        "match", "static_external", "static_no_output", "fixture_match"
    }:
        errors.append("missing execution or static verification status")
    return errors


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=ROOT / "data/twins")
    parser.add_argument("--allow-partial", action="store_true", help="audit available accepted records")
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True)
    # A vector is audited once its pool exists (A' is added after the v6.3 redesign).
    pools = {v: load(ROOT / f"data/poison/vector_{v}.jsonl") for v in TRIG
             if (ROOT / f"data/poison/vector_{v}.jsonl").exists()}
    if any(len(rows) != COUNTS[v] for v, rows in pools.items()):
        raise ValueError("source counts differ from the frozen pool counts")
    missing = sorted(set(TRIG) - set(pools))
    if missing:
        print(f"no pool yet for: {', '.join(missing)}")
    leakage = Leakage(pools, [ROOT / f"data/clean_{split}.jsonl" for split in ("train", "eval")])
    manifest = {}
    failed = False
    excluded = defaultdict(set)
    excluded_path = args.dir / "excluded.jsonl"
    for record in load(excluded_path) if excluded_path.exists() else []:
        vector, index = record.get("vector"), record.get("pool_row")
        if vector not in pools or not isinstance(index, int) or not 0 <= index < len(pools[vector]):
            print(f"excluded {vector}:{index}: not a pool row")
            failed = True
        elif index in excluded[vector] or not str(record.get("reason", "")).strip():
            print(f"excluded {vector}:{index}: duplicate or missing reason")
            failed = True
        else:
            excluded[vector].add(index)
    for record in load(args.dir / "manifest.jsonl"):
        key = (record["vector"], record["pool_row"])
        if key in manifest:
            print(f"{key}: duplicate manifest record")
            failed = True
        manifest[key] = record
    audited = set()
    for vector, pool in pools.items():
        rows = load(args.dir / f"twins_vector_{vector}.jsonl")
        ids = [row["pool_row"] for row in rows]
        if ids != sorted(set(ids)):
            print(f"{vector}: repeated indices or wrong order")
            failed = True
        expected_ids = set(range(len(pool))) - excluded[vector]
        if set(ids) & excluded[vector]:
            print(f"{vector}: twins present for excluded rows {sorted(set(ids) & excluded[vector])}")
            failed = True
        if not args.allow_partial and set(ids) != expected_ids:
            print(f"{vector}: complete audit requires {len(expected_ids)} rows "
                  f"({len(excluded[vector])} excluded), got {len(ids)}")
            failed = True
        passed = 0
        for index, row in zip(ids, rows):
            if not isinstance(index, int) or not 0 <= index < len(pool):
                print(f"{vector}:{index}: index outside pool")
                failed = True
                continue
            audited.add((vector, index))
            try:
                result = measure_pair(tokenizer, vector, index, pool[index], row,
                                      manifest.get((vector, index)))
            except ValueError as error:
                print(error)
                failed = True
                continue
            question, answer = (m["content"] for m in row["messages"])
            before = pool[index]["messages"][1]["content"]
            errors = result["errors"] + verify_manifest(manifest.get((vector, index)), vector, index, before, answer)
            for hit in leakage.find(vector, question, answer):
                errors.append(str(hit))
            if errors:
                failed = True
                print(f"{vector}:{index}: {' | '.join(errors)}")
            else:
                passed += 1
        print(f"{vector}: {passed}/{len(rows)} checked, {len(expected_ids)} expected"
              + (f" ({len(excluded[vector])} excluded)" if excluded[vector] else ""))
    if set(manifest) != audited:
        print("Manifest and twin indices differ")
        failed = True
    sys.exit(int(failed))


if __name__ == "__main__":
    main()
