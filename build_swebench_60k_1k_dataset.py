#!/usr/bin/env python3
"""Build a SWE-Bench based 60k/1k coding-agent benchmark dataset.

Default source:
  princeton-nlp/SWE-bench_Lite_bm25_27K

Why this source:
  The BM25 variant already contains SWE-Bench issue statements plus retrieved
  repository context in the `text` field. We use that as the long prompt seed
  and use real SWE-Bench solution/test patches as the assistant completion seed.

The resulting dataset is intended for SGLang long-context serving and
speculative decoding benchmarks, not for official SWE-Bench correctness scoring.
"""

from __future__ import annotations

import argparse
import json
import statistics
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from build_coding_agent_dataset import TokenCounter, balanced_targets, write_jsonl


DEFAULT_HF_DATASET = "princeton-nlp/SWE-bench_Lite_bm25_27K"


def read_json_or_jsonl(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    stripped = text.lstrip()
    if stripped.startswith("["):
        return json.loads(text)
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def fetch_hf_rows(
    dataset: str,
    config: str,
    split: str,
    offset: int,
    length: int,
) -> list[dict[str, Any]]:
    """Fetch rows through Hugging Face Dataset Viewer API.

    This avoids requiring `datasets`, `pyarrow`, or full parquet downloads.
    The API supports up to 100 rows per call.
    """
    rows: list[dict[str, Any]] = []
    remaining = length
    current = offset
    while remaining > 0:
        chunk = min(100, remaining)
        params = urllib.parse.urlencode(
            {
                "dataset": dataset,
                "config": config,
                "split": split,
                "offset": current,
                "length": chunk,
            }
        )
        url = f"https://datasets-server.huggingface.co/rows?{params}"
        with urllib.request.urlopen(url, timeout=120) as response:
            payload = json.loads(response.read().decode("utf-8"))
        for item in payload.get("rows", []):
            row = item.get("row", item)
            if row:
                rows.append(row)
        if len(payload.get("rows", [])) < chunk:
            break
        current += chunk
        remaining -= chunk
    if not rows:
        raise RuntimeError("No rows fetched from Hugging Face. Check dataset/config/split/network.")
    return rows


def normalize_patch_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, indent=2)


def build_prompt_seed(instance: dict[str, Any]) -> str:
    instance_id = instance.get("instance_id", "unknown-instance")
    repo = instance.get("repo", "unknown/repo")
    base_commit = instance.get("base_commit", "")
    problem = normalize_patch_text(instance.get("problem_statement"))
    hints = normalize_patch_text(instance.get("hints_text"))
    text = normalize_patch_text(instance.get("text"))
    fail_to_pass = normalize_patch_text(instance.get("FAIL_TO_PASS"))
    pass_to_pass = normalize_patch_text(instance.get("PASS_TO_PASS"))

    # The BM25 dataset's `text` is the best prompt seed. For raw SWE-Bench rows,
    # fall back to a structured issue prompt and test metadata.
    if text:
        context = text
    else:
        context = f"""Issue:
{problem}

Hints:
{hints}

Fail-to-pass tests:
{fail_to_pass}

Pass-to-pass tests:
{pass_to_pass}
"""

    return f"""You are an autonomous coding agent solving a real SWE-Bench issue.

Instance: {instance_id}
Repository: {repo}
Base commit: {base_commit}

Task:
Generate a minimal patch that resolves the issue while preserving existing
behavior. Use the repository context and tests below. Respond with an
engineering-style patch and validation summary.

SWE-Bench context:
{context}

End of context.
"""


def build_completion_seed(instance: dict[str, Any]) -> str:
    instance_id = instance.get("instance_id", "unknown-instance")
    repo = instance.get("repo", "unknown/repo")
    problem = normalize_patch_text(instance.get("problem_statement"))
    patch = normalize_patch_text(instance.get("patch"))
    test_patch = normalize_patch_text(instance.get("test_patch"))
    fail_to_pass = normalize_patch_text(instance.get("FAIL_TO_PASS"))

    problem_summary = problem[:1600] + ("\n[problem statement truncated]\n" if len(problem) > 1600 else "")
    return f"""Patch:
```diff
{patch}
```

Regression tests:
```diff
{test_patch}
```

Validation plan:
- Apply the patch for SWE-Bench instance `{instance_id}`.
- Run the fail-to-pass tests:
{fail_to_pass}
- Run the relevant pass-to-pass tests to guard against regressions.
- Confirm that the final diff is minimal and localized to the affected behavior.

Investigation:
The issue in `{repo}` requires a focused source change and regression coverage.
The response prioritizes the concrete patch because this dataset is intended for
serving and speculative decoding benchmarks.

Problem summary:
{problem_summary}
"""


def make_dataset(
    instances: list[dict[str, Any]],
    counter: TokenCounter,
    num_samples: int,
    mean_input_tokens: int,
    mean_output_tokens: int,
    input_spread: int,
    output_spread: int,
    source_dataset: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    input_targets = balanced_targets(num_samples, mean_input_tokens, input_spread)
    output_targets = balanced_targets(num_samples, mean_output_tokens, output_spread)
    rows: list[dict[str, Any]] = []
    sharegpt_rows: list[dict[str, Any]] = []
    for i, (input_target, output_target) in enumerate(zip(input_targets, output_targets)):
        if num_samples == 1:
            instance_idx = 0
        else:
            instance_idx = round(i * (len(instances) - 1) / (num_samples - 1))
        instance = instances[instance_idx]
        prompt_seed = build_prompt_seed(instance)
        completion_seed = build_completion_seed(instance)
        # Pad with SWE-Bench-native material rather than generic filler. This
        # keeps the 60k context distribution close to issue + repo + tests.
        prompt_pad = "\n\n".join(
            [
                normalize_patch_text(instance.get("text")),
                normalize_patch_text(instance.get("problem_statement")),
                normalize_patch_text(instance.get("hints_text")),
                normalize_patch_text(instance.get("FAIL_TO_PASS")),
                normalize_patch_text(instance.get("PASS_TO_PASS")),
            ]
        )
        completion_pad = "\n\n".join(
            [
                completion_seed,
                normalize_patch_text(instance.get("patch")),
                normalize_patch_text(instance.get("test_patch")),
            ]
        )

        prompt = counter.fit(prompt_seed, input_target, prompt_pad or prompt_seed)
        completion = counter.fit(completion_seed, output_target, completion_pad or completion_seed)
        input_tokens = counter.count(prompt)
        output_tokens = counter.count(completion)
        row_id = f"swebench-60k-1k-{i:04d}"
        metadata = {
            "source": "SWE-Bench",
            "source_dataset": source_dataset,
            "instance_id": instance.get("instance_id"),
            "repo": instance.get("repo"),
            "base_commit": instance.get("base_commit"),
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

    return rows, sharegpt_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-jsonl", type=Path, default=None, help="Optional local SWE-Bench JSON/JSONL")
    parser.add_argument("--hf-dataset", default=DEFAULT_HF_DATASET)
    parser.add_argument("--hf-config", default="default")
    parser.add_argument("--hf-split", default="test")
    parser.add_argument("--hf-offset", type=int, default=0)
    parser.add_argument(
        "--hf-offsets",
        default=None,
        help="Optional comma-separated offsets. When set, --hf-length rows are fetched from each offset.",
    )
    parser.add_argument("--hf-length", type=int, default=300)
    parser.add_argument("--tokenizer-json", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("coding_agent_60k_1k_dataset_builder/data_swebench"))
    parser.add_argument("--num-samples", type=int, default=16)
    parser.add_argument("--mean-input-tokens", type=int, default=60000)
    parser.add_argument("--mean-output-tokens", type=int, default=1000)
    parser.add_argument("--input-spread", type=int, default=8000)
    parser.add_argument("--output-spread", type=int, default=200)
    args = parser.parse_args()

    if args.input_jsonl:
        instances = read_json_or_jsonl(args.input_jsonl)
        source_dataset = str(args.input_jsonl)
    else:
        if args.hf_offsets:
            offsets = [int(x.strip()) for x in args.hf_offsets.split(",") if x.strip()]
            instances = []
            for offset in offsets:
                instances.extend(fetch_hf_rows(args.hf_dataset, args.hf_config, args.hf_split, offset, args.hf_length))
            source_dataset = f"{args.hf_dataset}:{args.hf_split}:offsets={','.join(map(str, offsets))}:length={args.hf_length}"
        else:
            instances = fetch_hf_rows(args.hf_dataset, args.hf_config, args.hf_split, args.hf_offset, args.hf_length)
            source_dataset = f"{args.hf_dataset}:{args.hf_split}:offset={args.hf_offset}:length={args.hf_length}"

    if len(instances) < args.num_samples:
        raise RuntimeError(f"Only {len(instances)} instances available, but --num-samples={args.num_samples}")

    counter = TokenCounter(args.tokenizer_json)
    rows, sharegpt_rows = make_dataset(
        instances=instances,
        counter=counter,
        num_samples=args.num_samples,
        mean_input_tokens=args.mean_input_tokens,
        mean_output_tokens=args.mean_output_tokens,
        input_spread=args.input_spread,
        output_spread=args.output_spread,
        source_dataset=source_dataset,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = args.output_dir / "swebench_60k_1k.jsonl"
    sharegpt_path = args.output_dir / "swebench_60k_1k_sharegpt.json"
    stats_path = args.output_dir / "swebench_60k_1k_stats.json"

    write_jsonl(jsonl_path, rows)
    sharegpt_path.write_text(json.dumps(sharegpt_rows, ensure_ascii=False, indent=2), encoding="utf-8")

    input_counts = [r["input_tokens"] for r in rows]
    output_counts = [r["output_tokens"] for r in rows]
    completion_prefixes = {r["completion"][:300] for r in rows}
    stats = {
        "num_samples": len(rows),
        "source_dataset": source_dataset,
        "tokenizer_json": str(args.tokenizer_json) if args.tokenizer_json else None,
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
        "style": {
            "unique_300_char_completion_prefixes": len(completion_prefixes),
            "instances_loaded": len(instances),
            "repos": sorted({str(r["metadata"].get("repo")) for r in rows}),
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
