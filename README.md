# SWE-Bench 60k/1k Coding Agent Benchmark Dataset

本仓库包含一份基于 SWE-Bench 构造的 coding agent 长上下文 benchmark 数据集，目标用于 SGLang 部署场景下的吞吐、时延和 speculative decoding / MTP 效果评估。

## 数据集文件

数据位于 `data/` 目录：

- `data/swebench_60k_1k.jsonl`
  - 主数据文件，JSONL 格式，每行一条样本。
- `data/swebench_60k_1k_sharegpt.json`
  - ShareGPT 格式，适合 SGLang benchmark 脚本使用。
- `data/swebench_60k_1k_stats.json`
  - 数据集统计信息。

注意：`jsonl` 和 `json` 文件较大，已通过 Git LFS 管理。

## 数据规模与长度分布

当前版本包含 500 条样本。

Token 统计如下：

```json
{
  "num_samples": 500,
  "input_tokens": {
    "mean": 60000,
    "min": 52016,
    "max": 67984,
    "p50": 60000
  },
  "output_tokens": {
    "mean": 1000,
    "min": 800,
    "max": 1200,
    "p50": 1000
  },
  "unique_300_char_completion_prefixes": 498
}
```

也就是说，这份数据集不是每条样本严格固定 60k/1k，而是围绕目标长度分布：

- 平均 ISL: 60k tokens
- 平均 OSL: 1k tokens
- ISL 范围: 约 52k 到 68k
- OSL 范围: 约 800 到 1200

这种分布比所有请求等长更接近真实 coding agent workload。

## 数据来源

数据基于 SWE-Bench BM25 版本构造：

- Source dataset: `princeton-nlp/SWE-bench_bm25_27K`
- Split: `test`
- 采样 offset:
  - `0`
  - `800`
  - `1600`
- 每个 offset 拉取 `300` 条，共加载 `900` 条 SWE-Bench instances。
- 最终从这 900 条中均匀抽样生成 500 条 benchmark samples。

因此，这份数据不是简单取 SWE-Bench 的前 500 条。

覆盖的上游 repo 包括：

- `astropy/astropy`
- `django/django`
- `matplotlib/matplotlib`
- `scikit-learn/scikit-learn`
- `sphinx-doc/sphinx`

## 构造方法

每条样本由两部分组成：

1. Prompt
   - 使用 SWE-Bench issue statement。
   - 使用 SWE-Bench BM25 retrieved repository context。
   - 加入 repo、base commit、instance id 等元信息。
   - 按目标 input token 数进行裁剪或补齐。

2. Completion
   - 使用 SWE-Bench 真实 solution patch。
   - 使用 SWE-Bench 真实 test patch。
   - 加入 validation plan 和简短问题摘要。
   - 按目标 output token 数进行裁剪或补齐。

这样构造的原因是：如果 benchmark 中启用 speculative decoding / MTP，数据风格会直接影响 draft token acceptance rate。相比纯模板 completion，真实 SWE-Bench patch/test patch 更接近 coding agent 的输出分布，包含：

- 真实代码 diff
- 文件路径
- 测试修改
- issue 描述
- validation 语言

因此更适合评估 MTP 在 coding agent 场景下的实际收益。

## 生成命令

当前 500 条数据由以下命令生成：

```bash
python3 build_swebench_60k_1k_dataset.py \
  --hf-dataset princeton-nlp/SWE-bench_bm25_27K \
  --hf-split test \
  --hf-offsets 0,800,1600 \
  --hf-length 300 \
  --tokenizer-json /Users/yishum/Downloads/tokenizer.json \
  --num-samples 500 \
  --mean-input-tokens 60000 \
  --mean-output-tokens 1000 \
  --output-dir ./data
```

如果要在目标部署环境中复现，建议改用目标模型自己的 tokenizer，例如：

```bash
python3 build_swebench_60k_1k_dataset.py \
  --hf-dataset princeton-nlp/SWE-bench_bm25_27K \
  --hf-split test \
  --hf-offsets 0,800,1600 \
  --hf-length 300 \
  --tokenizer-json /model/deepseek-v4/tokenizer.json \
  --num-samples 500 \
  --mean-input-tokens 60000 \
  --mean-output-tokens 1000 \
  --output-dir ./data
```

## SGLang Benchmark 使用建议

如果 SGLang benchmark 脚本支持 ShareGPT 格式，优先使用：

```text
data/swebench_60k_1k_sharegpt.json
```

示例：

```bash
python3 -m sglang.bench_serving \
  --backend sglang \
  --dataset-name sharegpt \
  --dataset-path data/swebench_60k_1k_sharegpt.json \
  --num-prompts 500
```

实际参数会随 SGLang 版本变化。为了让生成长度接近 1k tokens，需要确认 benchmark 参数中设置了足够的 `max_new_tokens`，并根据需要启用 ignore-EOS 行为。

## 适用场景

这份数据适合：

- SGLang 长上下文 serving benchmark
- ISL/OSL = 60k/1k 的吞吐和时延测试
- speculative decoding / MTP acceptance rate 测试
- coding agent 类 workload 的端到端压测

不适合：

- 官方 SWE-Bench correctness 评测
- 模型修复能力打分
- 训练数据使用

本数据集是 serving benchmark dataset，不是 SWE-Bench scoring dataset。

## 脚本说明

仓库中包含两个脚本：

- `build_swebench_60k_1k_dataset.py`
  - SWE-Bench 专用构造脚本。
- `build_coding_agent_dataset.py`
  - 通用 token 控制和辅助逻辑。

运行前安装依赖：

```bash
pip install -r requirements.txt
```

## Attribution

This dataset is derived from SWE-Bench data and should be used with proper attribution to the SWE-Bench project and the original upstream repositories represented in SWE-Bench.

- SWE-Bench: https://github.com/SWE-bench/SWE-bench
- SWE-Bench BM25 dataset: https://huggingface.co/datasets/princeton-nlp/SWE-bench_bm25_27K
