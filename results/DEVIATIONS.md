# 协议偏离与环境适配说明（DEVIATIONS）

核心算法目录 `stego/` 与实验配置文件 `configs/full.yaml` **均未作任何修改**，严格按固定实验协议执行。为在目标 GPU 集群上顺利完成冒烟测试与分片调度，仅作了以下测试与调度层面的工程适配：

1. **等价性测试 CUDA Generator 设备匹配修复（`tests/test_equivalence.py`）**
   - **原因**：在集群环境 `torch==2.6.0+cu124`、`transformers==4.46.3` 下于 CUDA 上运行 `python -m tests.test_equivalence --n_tokens 100` 时，`ADSEncoder` / `ADSDecoder` 传入了 CPU 默认随机数生成器 `torch.default_generator`，与位于 GPU 上的概率张量设备不一致，触发 `RuntimeError: Expected a 'cuda' device type for generator but found 'cpu'`。
   - **改动**：将 `tests/test_equivalence.py` 第 119–123 行调整为当模型位于 `cuda` 设备时传入 `torch.cuda.default_generators[model.device.index]`。
   - **影响**：仅修改测试脚本调用方式，未改动 `stego/` 中任何实现；修复后等价性测试通过并输出 `ALL EQUIVALENT`（详见 `results/equivalence.json` 及 `logs/equivalence.log`）。

2. **多卡分片调度支持指定 GPU 编号（`scripts/run_sharded.sh` / `scripts/run_finish.sh`）**
   - **原因**：在共享 8 卡 RTX 4090 节点（`zju2`）上运行时，GPU 0–3 后续被同节点其他用户的常驻推理任务占用，仅 GPU 4–7 空闲可用。
   - **改动**：在调度脚本中增加指定空闲卡号（`CUDA_DEVICES=4,5,6,7`）的逻辑，同时保持分片数 `N=4` 全程不变。
   - **影响**：不改变任何实验超参数、随机种子、样本切分或计算精度；中断后利用断点续跑机制无缝补齐全部结果。
