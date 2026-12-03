# 信息隐藏课程结课项目：基于大语言模型的可证明安全文本隐写

主线：**用"带密钥、且不改变模型输出分布的采样"来隐藏信息**。以 Discop（S&P 2023）为起点，依次复现解决效率、容量和可用性三个问题的工作，最后延伸到使用同一机制的 LLM 水印：

| 角色 | 论文 | 代码 |
|---|---|---|
| 基线 | Discop: Provably Secure Steganography in Practice Based on "Distribution Copies"（S&P 2023） | `stego/methods/discop.py` |
| 核心 1 | SparSamp: Efficient Provably Secure Steganography Based on Sparse Sampling（USENIX Security 2025） | `stego/methods/sparsamp.py` |
| 核心 2 | Provable Secure Steganography Based on Adaptive Dynamic Sampling（ADS，USENIX Security 2026） | `stego/methods/ads.py` |
| 核心 3 | Provably Secure Disambiguating Neural Linguistic Steganography（SyncPool，TDSC 2024） | `stego/syncpool.py` |
| 延伸 | Scalable watermarking for identifying large language model outputs（SynthID-Text，Nature 2024） | `stego/watermark/synthid.py` |

选题理由与实验设计见 [`docs/topic.md`](docs/topic.md)。结课报告见 [`report/main.pdf`](report/main.pdf)（LaTeX 源文件 `report/main.tex`，XeLaTeX 编译）。**在 GPU 集群上复现，请按 [`AGENT.md`](AGENT.md) 操作。**

## 目录

```
stego/                      方法实现（逐步采样接口）
  lm.py                     模型封装：KV cache 增量生成、top-p/温度、特殊 token 屏蔽、token 字节表
  methods/                  random(载体) / hc(非安全基线) / discop / sparsamp / ads
  syncpool.py               SyncPool 歧义池 + 同步采样（可包裹任意方法）
  watermark/synthid.py      SynthID 锦标赛采样水印与检测
  pipeline.py               编码/解码循环（token 级、文本级、SyncPool 文本级、水印生成）
experiments/run.py          实验 exp1/exp3/exp4/exp5（断点续跑、按 prompt 分片）
analysis/                   汇总表 aggregate.py、安全性分析 security.py (exp2)、出图 plots.py
tests/test_equivalence.py   与 SparSamp、ADS 官方代码的逐 token / 逐比特等价性测试
third_party/                官方代码快照（SparSamp Zenodo artifact、ADS Zenodo notebook）
configs/                    full.yaml（集群正式协议）、quick.yaml（CPU 冒烟测试）
data/                       prompt：InstructionWild 前 1000 条（来自 ADS artifact）、IMDB 上下文 1000 条（来自 SparSamp artifact）
results/  figures/          实验输出（由集群运行后提交）
```

## 快速开始（CPU 也可以）

```bash
pip install -r requirements.txt
python -m tests.test_equivalence --n_tokens 40        # 应输出 ALL EQUIVALENT
python -m experiments.run --config configs/quick.yaml --exp all
python -m analysis.aggregate --results results/quick
python -m analysis.security --results results/quick
python -m analysis.plots --results results/quick
```

## 统一接口

每个隐写采样器只看到下一 token 的概率向量 `p`（一维张量），返回所选位置；解码器看到同一个 `p` 和观测到的位置，恢复比特：

```python
enc = SparSampEncoder(bits, seed, block_size=32)
pos = enc.step(p)                  # 发送方
dec = SparSampDecoder(seed, block_size=32)
dec.step(p, pos); dec.bits()       # 接收方
```

因此同一个生成循环可以驱动所有方法；SyncPool 只需把 token 级分布替换为歧义池级分布，就能包裹任意方法。

## 来源与致谢

- SparSamp 官方 artifact：https://doi.org/10.5281/zenodo.15025436 （`third_party/sparsamp_official`）
- ADS 官方 artifact：https://doi.org/10.5281/zenodo.18152848 （`third_party/ads_official`）
- 以上代码与数据版权归原作者所有，仅用于课程学习与复现。
