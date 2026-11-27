# AGENT.md：在 GPU 集群上复现本仓库全部实验并把数据传回

本文件写给在 GPU 集群上执行复现的 coding agent（也适合人直接照做）。目标是**按固定协议跑完 exp1/exp3/exp4/exp5，跑通分析脚本，把原始数据、汇总表、图和环境信息提交回本仓库**。报告写作不在本文件的范围内：数据传回后，另行用 experiment-report-skill 基于这些数据写作。

选题背景与每个实验回答什么问题，见 `docs/topic.md`。代码结构见 `README.md`。

---

## 0. 规则（务必遵守）

1. **不要修改算法代码**（`stego/` 下所有文件）和 `configs/full.yaml` 的实验参数。它们决定实验协议，SparSamp/ADS 的实现与官方代码做过逐行等价性测试。
2. 如果为了跑通**不得不**改动（例如 OOM 时改 dtype、减少 prompt 数、某模型下载不了而换模型），把改动、原因和影响写进 `results/DEVIATIONS.md`，并在提交说明里提一句。不要悄悄改。
3. **不要为了让数字好看而重跑或挑选结果。** 失败、报错、提取成功率不是 100%，都如实保留在数据里；分析脚本会统计它们。
4. 所有实验都可以断点续跑：重复执行同一条命令会跳过已经完成的 prompt。中断后直接重跑即可，不要删已有的 `results/raw`。
5. 只提交第 6 节列出的文件。不要提交模型权重、HF 缓存、虚拟环境。

---

## 1. 环境

需要：Linux、NVIDIA GPU（7B 模型 bf16 约需 16 GB 显存；1.5B 及 GPT-2 用 fp32，8 GB 足够）、Python 3.10–3.12、能访问 HuggingFace（或镜像）。

```bash
git clone https://github.com/hanami-ume/information-hidden-final.git
cd information-hidden-final
git checkout claude/funny-faraday-ukkvpc    # 若已合并到 main，则用 main
```

```bash
conda create -n pss python=3.11 -y
conda activate pss
# 先按集群 CUDA 版本装 torch，例如 CUDA 12.1：
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

画图需要中文字体，二选一：

```bash
sudo apt-get install -y fonts-noto-cjk         # 有 root 权限时
```

```bash
# 无 root：下载任意 CJK 字体文件，并用环境变量指定（例：Noto Sans CJK）
export PSS_CJK_FONT=/path/to/NotoSansCJK-Regular.ttc
```

记录环境（后面要提交）：

```bash
python scripts/collect_env.py
```

## 2. 下载模型

```bash
# 访问不了 huggingface.co 时先设置镜像：export HF_ENDPOINT=https://hf-mirror.com
python scripts/download_models.py --config configs/full.yaml
```

会下载 `openai-community/gpt2`、`Qwen/Qwen2.5-1.5B-Instruct`、`Qwen/Qwen2.5-7B-Instruct`。计算节点不能上网时，在登录节点下载，并确保计算节点能读到同一个 `HF_HOME`。

## 3. 冒烟测试（约 5–10 分钟，必须先做）

**(a) 与官方代码的等价性测试。** 必须输出 `ALL EQUIVALENT`；结果写入 `results/equivalence.json`（这个文件要提交）。

```bash
mkdir -p logs && python -m tests.test_equivalence --n_tokens 100 2>&1 | tee logs/equivalence.log
```

如果出现 `MISMATCH FOUND`：不要改代码，把完整输出存进 `results/DEVIATIONS.md`，然后继续后面的步骤。

**(a2) SyncPool 自检。** 必须输出 `ALL OK`（快速分池与参考实现一致、歧义池对前缀封闭、三种方法的文本级往返提取都成功）。

```bash
python -m tests.test_syncpool 2>&1 | tee logs/syncpool_test.log
```

**(b) 迷你配置跑通全流程。** 在 GPU 上几分钟即可完成，输出在 `results/quick/`（**不要提交**这个目录）。

```bash
python -m experiments.run --config configs/quick.yaml --exp all
python -m analysis.aggregate --results results/quick
python -m analysis.security --results results/quick
python -m analysis.plots --results results/quick
```

检查 `results/quick/summary/summary.md`：

- exp1 表中 discop/sparsamp/ads/hc 的 `success_rate` 应为 1.0；
- `fatal errors` 小节应不存在或为空；
- `results/quick/figures/` 下应有 PNG，并且中文能正常显示。

## 4. 正式实验

先估计时间：`--dry` 只列出任务和待完成数量，不运行。

```bash
python -m experiments.run --config configs/full.yaml --exp all --dry
```

参考耗时（单张 A100 级 GPU，单进程）：

| 实验 | 内容 | 估计 GPU 时 |
|---|---|---|
| exp1 | 3 模型 × 2 个 top-p × 5 方法 × 200 prompt × 200 token（编码 + 解码） | 6–8 h |
| exp3 | 3 模型 × 3 方法 ×（top-p=0.95 200 prompt + top-p=1.0 100 prompt），每个 prompt 跑普通版 + SyncPool 版 | 5–6 h |
| exp4 | Qwen-1.5B：SynthID 300 prompt + 隐写脆弱性 3 方法 × 100 prompt × 7 档扰动 | 2–3 h |
| exp5 | Qwen-1.5B 参数扫描，约 16 个设置 × 100 prompt | 3 h |

主要耗时来自逐 token 的 Python 循环；Discop 在 top-p=1.0 时需要对整个词表建 Huffman 树，是最慢的一项（这本身也是要测的结论之一，所以配置里把它的 prompt 数减为 100）。

### 4.1 单卡顺序执行

```bash
bash scripts/run_all.sh
```

### 4.2 多卡并行（推荐）

同一节点上有 N 张卡：每个实验按 prompt 切成 N 片，第 i 片跑在 GPU i 上。

```bash
N=4 bash scripts/run_sharded.sh exp1
N=4 bash scripts/run_sharded.sh exp3
N=4 bash scripts/run_sharded.sh exp4
N=4 bash scripts/run_sharded.sh exp5
```

也可以只跑某个模型，以平衡负载，例如 `MODELS=qwen7b N=4 bash scripts/run_sharded.sh exp1`。

注意：**一个实验开始后，N 不要再改。** 分片文件名包含 N，换 N 会从头重跑（旧文件不会被覆盖，但会产生重复工作）。

### 4.3 Slurm

```bash
mkdir -p logs
sbatch --array=0-3 --export=ALL,EXP=exp1,N=4 scripts/slurm_job.sh
```

先编辑 `scripts/slurm_job.sh` 里激活环境的那一行。

### 4.4 运行中的检查

- 日志每 10 个 prompt 打印一次进度和预计剩余时间。
- 某个 prompt 出错时，会记录一条带 `fatal_error` 的记录然后继续；分析时会统计这类错误。偶发几条可以接受；大量出现时，查看 traceback（记录在 `.jsonl.gz` 里），按第 7 节排查。

## 5. 分析与出图（CPU 即可）

```bash
python -m analysis.aggregate      # -> results/summary/*.csv, summary.md
python -m analysis.security       # exp2 -> results/summary/exp2_security.csv（追加到 summary.md）
python -m analysis.plots          # -> figures/*.png
```

顺序不能换：`security` 会把内容追加到 `aggregate` 生成的 `summary.md`。

完成后自检，并把下面这些情况如实写进 `results/NOTES.md`（只写观察到的事实，不写解释）：

1. exp1 中三种 PSS 方法和 HC 的 `success_rate`。正常应为 1.0；不是 1.0 时，写明模型、方法、top-p 和失败条数。
2. 每个模型下 exp1 的 `hit_max_tokens`（SparSamp 在最大长度内未能完成最后一个分组的样本数）。
3. exp2：HC 的检测准确率应明显高于 0.5（阳性对照）。如果不是，写下来。
4. `fatal_error` 的总数，以及最常见的报错信息。
5. 实际使用的 GPU 型号、分片数、各实验的实际耗时（可以从 `logs/` 里看）。

## 6. 提交数据

提交下列内容：

```
results/raw/**                # 原始逐样本记录 (*.jsonl.gz)
results/summary/**            # 汇总表 (csv + summary.md)
results/equivalence.json      # 等价性测试结果
results/ENV.json              # 环境信息
results/NOTES.md              # 第 5 节的自检记录
results/DEVIATIONS.md         # 如有偏离协议的改动
figures/*.png                 # 图
logs/*.log                    # 运行日志（含 equivalence.log、syncpool_test.log；单个文件超过 5 MB 时只保留首尾各 200 行）
```

```bash
git add results/raw results/summary results/*.json results/*.md figures logs
git commit -m "Add full experiment results (exp1-exp5) from GPU cluster"
git push origin HEAD
```

`results/raw` 全部加起来预计 30–80 MB。如果某个单文件超过 90 MB，GitHub 会拒绝推送：用 `--shard` 拆分重跑那一项，或者把该文件改用 Git LFS 提交，并在 `NOTES.md` 中说明。

推送被拒绝（远端有新提交）时，先 `git pull --no-rebase` 合并，再推送；不要使用 `--force`。

## 7. 常见问题

| 现象 | 处理 |
|---|---|
| `TypeError ... past_key_values` 或与 cache 相关的报错 | transformers 版本过新或过旧。`pip install "transformers==4.46.3"`（ADS 官方使用的版本）后重跑。 |
| 7B 模型 OOM | 确认配置里的 `dtype: bfloat16` 生效；仍然不够时，在 `results/DEVIATIONS.md` 中记录后，用 `--models gpt2,qwen1.5b` 跳过 7B。 |
| exp1 的 `success_rate` < 1，`decode_error` 为 `token_outside_candidates` 或 `ValueError` | 编码端与解码端看到的概率分布不一致（GPU 数值不确定性）。不要改代码；把受影响的模型/方法/条数记入 `NOTES.md`。若只在 7B bf16 上出现，可以另跑一份 `dtype: float32` 的结果作为补充（同样记入 `DEVIATIONS.md`）。 |
| exp3 的 `syncpool_success_rate` < 1 | 查看记录里的 `syncpool.decode_error` 和 `utf8_roundtrip_ok`。文本在 UTF-8 编码下有损（例如生成了半个多字节字符）时，接收方拿不到原始字节，这类情况要单独统计，汇总表里的 `utf8_lossy_rate` 就是这个比例。如实记录即可。 |
| Discop 太慢 | 正常现象，这本身就是要测的结论。可以把 discop 单独放到一个分片或节点上跑。 |
| 图中中文显示为方块 | 见第 1 节，安装 CJK 字体或设置 `PSS_CJK_FONT`，然后只重跑 `python -m analysis.plots`。 |
| HuggingFace 下载失败 | `export HF_ENDPOINT=https://hf-mirror.com`；或者在别处下载后，把配置中的 `path` 改成本地目录（记入 `DEVIATIONS.md`）。 |
