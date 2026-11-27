# 选题与主线：基于大语言模型的可证明安全文本隐写

## 一句话主线

**"带密钥、且不改变模型输出分布的采样"**：可证明安全隐写（Provably Secure Steganography, PSS）的核心是用由密钥驱动的伪随机数替代采样器的随机数，使载密文本分布 $P_s$ 严格等于载体分布 $P_c$。沿着这条主线，依次解决三个实际问题：

| 环节 | 问题 | 论文（002 清单位置） | 本仓库对应代码 |
|---|---|---|---|
| 起点 | 早期方法（AC/ADG/Meteor）改动了分布，存在 KL 偏差 | Discop, S&P 2023（范例已复现，作为基线） | `stego/methods/discop.py` |
| 核心 1：效率 | Discop 每步需构造分布副本，递归版要建 Huffman 树，开销大 | **SparSamp**, USENIX Security 2025（2.3-5） | `stego/methods/sparsamp.py`（官方代码逐行移植 + 等价性测试） |
| 核心 2：容量 | 如何让每 token 嵌入的比特数自适应于当步熵、提高熵利用率 | **ADS（自适应动态采样）**, USENIX Security 2026（2.3-2） | `stego/methods/ads.py`（官方 notebook 移植 + 等价性测试） |
| 核心 3：可用性 | 发送 token 序列、传输文本，接收方重分词结果可能不同（分词歧义），导致提取失败；旧的消歧方法会破坏可证安全 | **SyncPool**, TDSC 2024（2.3-6） | `stego/syncpool.py`（按论文自行实现） |
| 延伸 | 同一"保分布的密钥采样"用于水印：只携带 1 比特（"由该模型生成"），但要求鲁棒 | **SynthID-Text**, Nature 2024（2.3-1） | `stego/watermark/synthid.py`（按论文自行实现） |
| 阅读（不复现） | 理论框架、熵收集机制 | Shimmer、A Framework for Designing PSS（USENIX Security 2025） | — |

## 实验设计与主线的对应

| 实验 | 回答的问题 | 主线环节 |
|---|---|---|
| exp1 容量/速度/正确性 | 三种 PSS 方法的嵌入率、熵利用率、算法开销、提取正确率；对比非安全基线 HC | 效率（SparSamp）、容量（ADS） |
| exp2 安全性 | 载密文本能否被隐写分析器区分（白盒模型特征检测器 + 黑盒字符 n-gram 检测器）；HC 作为阳性对照 | 可证明安全的经验验证 |
| exp3 分词歧义 | 歧义发生率、直接重分词提取的失败率、SyncPool 的修复效果与容量代价 | 可用性（SyncPool） |
| exp4 水印 vs 隐写 | SynthID 检测性能随长度变化；同一随机替换扰动下水印仍可检测、隐写提取崩溃 | 延伸（SynthID） |
| exp5 参数扫描 | SparSamp 分组长度、ADS 候选规模、温度（熵）、Discop 递归与否 | 机理分析 |

## 模型

- GPT-2（124M，基础模型，IMDB 上下文）：SparSamp 论文使用的模型。
- Qwen2.5-1.5B-Instruct（主模型，指令 prompt，聊天模板）。
- Qwen2.5-7B-Instruct（大模型，对应 ADS 论文使用的 7B 级聊天模型）。

## 实现说明

- SparSamp、ADS 的算法部分与官方代码**逐行对应**，`tests/test_equivalence.py` 在相同模型、prompt、消息、种子下比较我们的实现与官方函数，要求生成 token 与提取比特完全一致。
- Discop、SyncPool、SynthID 的官方代码托管在 GitHub，构建环境无法访问，按论文描述自行实现；三者的分布保持性质可以从 exp2 的安全性检验中看到。
- 所有方法共用一个"逐步采样"接口：采样器只拿到下一 token 的概率向量并返回所选位置，因此同一个生成循环驱动所有方法，SyncPool 也只需把 token 级分布换成歧义池级分布即可包裹任何方法。
- 为了让所有方法面对相同的定长生成任务，EOS 等特殊 token 被屏蔽；载体（随机采样）使用同一个屏蔽后的分布，因此安全性比较是公平的。
- 伪随机数使用 Python `random`（与 SparSamp 官方一致）和 `torch.Generator`；真实部署应换成以共享密钥为种子的密码学安全 PRNG，这不影响本实验测量的任何量。
