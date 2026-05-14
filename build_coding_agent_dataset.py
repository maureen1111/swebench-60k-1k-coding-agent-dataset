#!/usr/bin/env python3
"""Build a long-context coding-agent benchmark dataset.

The generated dataset is designed for serving benchmarks where the target is an
average ISL/OSL around 60k/1k tokens. It uses real open-source repository files
as context and synthetic coding-agent tasks/completions to control lengths.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

try:
    from tokenizers import Tokenizer
except Exception:  # pragma: no cover - fallback for minimal environments
    Tokenizer = None


CODE_EXTS = {
    ".py",
    ".rs",
    ".go",
    ".java",
    ".js",
    ".ts",
    ".tsx",
    ".jsx",
    ".cpp",
    ".cc",
    ".c",
    ".h",
    ".hpp",
    ".cu",
    ".sh",
    ".md",
    ".rst",
    ".toml",
    ".yaml",
    ".yml",
    ".json",
    ".ini",
    ".cfg",
}

SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    "node_modules",
    ".mypy_cache",
    ".pytest_cache",
    "dist",
    "build",
    "target",
    ".ruff_cache",
}


TASK_TEMPLATES = [
    (
        "Investigate a performance regression in long-context serving. "
        "Identify the likely bottleneck in the provided repository context, "
        "propose a minimal code change, and include the tests or benchmark "
        "signals you would use to validate it."
    ),
    (
        "Act as a coding agent maintaining this repository. A customer reports "
        "that an inference configuration is rejected even though the backend has "
        "a valid optimized execution path. Find the relevant validation and "
        "configuration flow, then describe a targeted patch."
    ),
    (
        "Review the repository context and prepare a production-quality fix for "
        "a model-serving configuration issue. Keep the patch narrowly scoped, "
        "preserve existing behavior for unrelated backends, and define a focused "
        "regression test."
    ),
    (
        "Optimize the serving path for a MoE model. Use the surrounding code to "
        "reason about quantization, communication, memory footprint, and SLA "
        "validation. Return an implementation plan and verification strategy."
    ),
]


COMPLETION_TEMPLATE = """Root cause:
The request fails because the generic validation path treats this model/backend
combination as unsupported before the backend-specific optimized path can apply.
The correct fix is to keep the existing rejection behavior for unsupported
hardware/backend combinations, while adding a narrow exception for the explicitly
validated serving path.

Implementation summary:
1. Thread the backend-specific option through the CLI experiment parser into the
   task configuration.
2. Add a narrowly scoped validation exception guarded by model family, backend,
   hardware family, and MoE runner backend.
3. Map the model to the quantization mode that reflects the actual runtime
   behavior: compressed expert weights in memory with BF16-class compute.
4. Add a regression test that proves the optimized path is accepted and that the
   unrelated backend remains rejected.

Patch outline:
```diff
--- a/src/package/cli/main.py
+++ b/src/package/cli/main.py
@@
+ pass backend-specific MoE options through experiment configs

--- a/src/package/sdk/task.py
+++ b/src/package/sdk/task.py
@@
+ allow only the validated backend-specific optimized path
+ infer the correct MoE quantization mode for this path

--- a/tests/unit/sdk/models/test_model_config.py
+++ b/tests/unit/sdk/models/test_model_config.py
@@
+ add one positive test for the optimized backend path
+ retain one negative test for unsupported backend behavior
```

Validation:
- Run the focused unit test for the model configuration path.
- Instantiate the task configuration directly and confirm the inferred quant mode.
- Run a small serving simulation to verify the configuration reaches the Pareto
  analysis stage.
- Compare the generated memory estimate against the expected compressed-weight
  footprint.

Risk assessment:
The change is low risk because it is guarded by exact model family and backend
conditions. It does not alter the default path for other models, other serving
backends, or hardware that does not use the optimized kernel path.

Final recommendation:
Land the narrow validation and quantization mapping change first, then follow up
with a benchmark note documenting the serving command, model path, quantization
assumption, and measured SLA results.
"""


@dataclass
class SourceFile:
    path: str
    text: str


class TokenCounter:
    def __init__(self, tokenizer_json: Path | None, chars_per_token: float = 3.6) -> None:
        self.tokenizer = None
        self.chars_per_token = chars_per_token
        if tokenizer_json:
            if Tokenizer is None:
                raise RuntimeError("tokenizers is not installed; omit --tokenizer-json or install tokenizers")
            self.tokenizer = Tokenizer.from_file(str(tokenizer_json))

    def encode(self, text: str) -> list[int]:
        if self.tokenizer is None:
            return list(range(max(1, int(len(text) / self.chars_per_token))))
        return self.tokenizer.encode(text).ids

    def count(self, text: str) -> int:
        return len(self.encode(text))

    def fit(self, text: str, target_tokens: int, pad_text: str) -> str:
        if self.tokenizer is None:
            target_chars = int(target_tokens * self.chars_per_token)
            if len(text) >= target_chars:
                return text[:target_chars]
            repeated = []
            while len(text) + sum(len(x) for x in repeated) < target_chars:
                repeated.append("\n" + pad_text)
            return (text + "".join(repeated))[:target_chars]

        ids = self.tokenizer.encode(text).ids
        if len(ids) < target_tokens:
            pad_ids = self.tokenizer.encode("\n" + pad_text).ids
            if not pad_ids:
                pad_ids = self.tokenizer.encode(" padding").ids
            needed = target_tokens - len(ids)
            repeats = (needed // len(pad_ids)) + 1
            ids = ids + (pad_ids * repeats)[:needed]
        else:
            ids = ids[:target_tokens]
        fitted = self.tokenizer.decode(ids, skip_special_tokens=False)
        # BPE decode -> encode is not always perfectly length-preserving. Tighten
        # the result with a few corrective passes so benchmark stats match the
        # requested distribution as closely as possible.
        for _ in range(12):
            current_ids = self.tokenizer.encode(fitted).ids
            current_len = len(current_ids)
            if current_len == target_tokens:
                return fitted
            if current_len > target_tokens:
                fitted = self.tokenizer.decode(current_ids[:target_tokens], skip_special_tokens=False)
                continue
            missing = target_tokens - current_len
            filler_ids = self.tokenizer.encode("\n" + ("detail " * (missing + 16))).ids
            if not filler_ids:
                filler_ids = self.tokenizer.encode(" padding").ids
            fitted += self.tokenizer.decode(filler_ids[:missing], skip_special_tokens=False)
        return fitted


def is_binaryish(data: bytes) -> bool:
    if b"\x00" in data:
        return True
    if not data:
        return False
    printable = sum(1 for b in data if b in b"\n\r\t" or 32 <= b <= 126 or b >= 128)
    return printable / len(data) < 0.85


def iter_source_files(source_roots: Iterable[Path], max_file_bytes: int) -> list[SourceFile]:
    files: list[SourceFile] = []
    for root in source_roots:
        root = root.resolve()
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            if any(part in SKIP_DIRS for part in path.parts):
                continue
            if path.suffix.lower() not in CODE_EXTS:
                continue
            try:
                data = path.read_bytes()
            except OSError:
                continue
            if len(data) == 0 or len(data) > max_file_bytes or is_binaryish(data):
                continue
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError:
                text = data.decode("utf-8", errors="ignore")
            text = text.strip()
            if len(text) < 200:
                continue
            rel = f"{root.name}/{path.relative_to(root)}"
            files.append(SourceFile(rel, text))
    if not files:
        raise RuntimeError("No usable source files found. Check --source-root.")
    return files


def balanced_targets(num_samples: int, mean: int, spread: int) -> list[int]:
    if num_samples == 1:
        return [mean]
    targets = []
    for i in range(num_samples):
        centered = 2 * ((i + 0.5) / num_samples) - 1
        targets.append(int(round(mean + spread * centered)))
    delta = mean * num_samples - sum(targets)
    idx = 0
    while delta != 0:
        step = 1 if delta > 0 else -1
        targets[(num_samples // 2 + idx) % num_samples] += step
        delta -= step
        idx += 1
    return targets


def make_snippet(file: SourceFile, max_chars: int = 12000) -> str:
    text = file.text
    if len(text) > max_chars:
        digest = hashlib.sha1(file.path.encode("utf-8")).hexdigest()
        offset_seed = int(digest[:8], 16)
        start = offset_seed % max(1, len(text) - max_chars)
        text = text[start : start + max_chars]
    return f"\n\n<file path=\"{file.path}\">\n{text}\n</file>\n"


def build_prompt(files: list[SourceFile], sample_id: int, counter: TokenCounter, target_tokens: int) -> tuple[str, list[str]]:
    task = TASK_TEMPLATES[sample_id % len(TASK_TEMPLATES)]
    header = f"""You are an autonomous coding agent working on a real open-source repository.

Benchmark task id: coding-agent-60k-1k-{sample_id:04d}

User request:
{task}

Instructions:
- Read the repository context carefully.
- Infer the relevant modules and data flow from the provided files.
- Return a concise but production-grade answer with root cause, patch plan,
  validation plan, and risk assessment.
- Do not invent APIs that are inconsistent with the repository context.
- Treat the context as the source of truth.

Repository context follows. It may include source code, tests, configuration,
documentation, and benchmark utilities.
"""

    selected: list[str] = []
    body_parts = [header]
    start = (sample_id * 37) % len(files)
    for offset in range(len(files) * 2):
        file = files[(start + offset) % len(files)]
        body_parts.append(make_snippet(file))
        selected.append(file.path)
        current = "\n".join(body_parts)
        if counter.count(current) >= target_tokens + 1000:
            break

    footer = """

End of repository context.

Now solve the user request. Focus on the highest-impact change and include
specific validation steps.
"""
    prompt = "\n".join(body_parts) + footer
    pad = "\n".join(make_snippet(files[(start + i) % len(files)], max_chars=4000) for i in range(4))
    prompt = counter.fit(prompt, target_tokens, pad)
    return prompt, selected


def build_completion(sample_id: int, counter: TokenCounter, target_tokens: int) -> str:
    pad = f"""

Additional validation detail for sample {sample_id}:
- Compare baseline and patched behavior with identical request shapes.
- Record TTFT, TPOT, request throughput, GPU memory, and queue depth.
- Confirm the change is disabled for unrelated backends and model families.
- Keep the final patch small enough for a focused code review.
"""
    completion = COMPLETION_TEMPLATE + pad
    return counter.fit(completion, target_tokens, COMPLETION_TEMPLATE + pad)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", action="append", required=True, help="Open-source repo/dataset root")
    parser.add_argument("--tokenizer-json", type=Path, default=None, help="Path to tokenizer.json")
    parser.add_argument("--output-dir", type=Path, default=Path("coding_agent_60k_1k_dataset_builder/data"))
    parser.add_argument("--num-samples", type=int, default=16)
    parser.add_argument("--mean-input-tokens", type=int, default=60000)
    parser.add_argument("--mean-output-tokens", type=int, default=1000)
    parser.add_argument("--input-spread", type=int, default=8000)
    parser.add_argument("--output-spread", type=int, default=200)
    parser.add_argument("--max-file-bytes", type=int, default=256_000)
    parser.add_argument("--seed", type=int, default=20260514)
    args = parser.parse_args()

    random.seed(args.seed)
    source_roots = [Path(p) for p in args.source_root]
    counter = TokenCounter(args.tokenizer_json)
    files = iter_source_files(source_roots, args.max_file_bytes)

    input_targets = balanced_targets(args.num_samples, args.mean_input_tokens, args.input_spread)
    output_targets = balanced_targets(args.num_samples, args.mean_output_tokens, args.output_spread)

    rows: list[dict] = []
    sharegpt_rows: list[dict] = []
    for i, (input_target, output_target) in enumerate(zip(input_targets, output_targets)):
        prompt, selected_files = build_prompt(files, i, counter, input_target)
        completion = build_completion(i, counter, output_target)
        input_tokens = counter.count(prompt)
        output_tokens = counter.count(completion)
        row_id = f"coding-agent-60k-1k-{i:04d}"
        metadata = {
            "source_roots": [str(p) for p in source_roots],
            "source_type": "open_source_repository_context",
            "selected_files": selected_files[:64],
            "target_input_tokens": input_target,
            "target_output_tokens": output_target,
        }
        row = {
            "id": row_id,
            "prompt": prompt,
            "completion": completion,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "metadata": metadata,
            "conversations": [
                {"from": "human", "value": prompt},
                {"from": "gpt", "value": completion},
            ],
        }
        rows.append(row)
        sharegpt_rows.append(
            {
                "id": row_id,
                "conversations": row["conversations"],
                "metadata": {
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    **metadata,
                },
            }
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = args.output_dir / "coding_agent_60k_1k.jsonl"
    sharegpt_path = args.output_dir / "coding_agent_60k_1k_sharegpt.json"
    stats_path = args.output_dir / "coding_agent_60k_1k_stats.json"

    write_jsonl(jsonl_path, rows)
    sharegpt_path.write_text(json.dumps(sharegpt_rows, ensure_ascii=False, indent=2), encoding="utf-8")

    input_counts = [r["input_tokens"] for r in rows]
    output_counts = [r["output_tokens"] for r in rows]
    stats = {
        "num_samples": len(rows),
        "tokenizer_json": str(args.tokenizer_json) if args.tokenizer_json else None,
        "source_roots": [str(p) for p in source_roots],
        "input_tokens": {
            "mean": statistics.mean(input_counts),
            "min": min(input_counts),
            "max": max(input_counts),
            "p50": statistics.median(input_counts),
        },
        "output_tokens": {
            "mean": statistics.mean(output_counts),
            "min": min(output_counts),
            "max": max(output_counts),
            "p50": statistics.median(output_counts),
        },
        "files": {
            "usable_source_files": len(files),
            "max_file_bytes": args.max_file_bytes,
        },
        "outputs": {
            "jsonl": str(jsonl_path),
            "sharegpt": str(sharegpt_path),
            "stats": str(stats_path),
        },
    }
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
