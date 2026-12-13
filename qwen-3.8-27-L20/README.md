# Qwen3.8-27B 在 2×NVIDIA L20 上的推理性能评测

**测试日期**：2026-12-13　**被测主机**：单机 4 × NVIDIA L20（VMware 直通），实验使用其中 2 张
**被测模型**：Qwen3.8-27B-FP8 + Qwen3.8-27B-DFlash2（SGLang 0.5.19）

---

## 摘要

本文在双卡 NVIDIA L20 上评测 Qwen3.8-27B（27.78B Dense，FP8）的单请求推理性能，
回答三个部署问题：投机解码（DFlash2）的收益、张量并行（TP=1 vs TP=2）的取舍、
以及热降频对测量结论的影响。测试统一采用单请求、贪心解码、`ignore_eos` 强制生成 4096 token、
随机前缀规避 prefix cache。

主要结论：

- **F1｜投机解码有效且只作用于生成阶段。** DFlash2 使 decode 提升 **1.45–1.99×**，
  prefill 与自回归基线一致（1,076 vs 1,088 tok/s）。
- **F2｜TP=2 显著拖慢 prefill。** 同 9K 输入，TP=1 为 2.96 s、TP=2 为 7.89 s；
  单卡 3,038 tok/s、双卡 1,138 tok/s，**单卡反而快 2.67×**。根因是两卡间无 P2P。
- **F3｜TP=2 对 decode 有利，但未打满带宽。** 自回归 decode 为 30–31 tok/s，
  约为双卡带宽 roofline 的 50%；开启 DFlash2 后有效吞吐 45–60 tok/s。
- **F4｜散热不接管就会降频。** 风扇看门狗关闭时峰值 87 °C、触发 80 次 thermal slowdown；
  开启后峰值 79 °C、**0 次降频**。前者测得的吞吐不代表硬件能力。

---

## 1. 引言

L20（Ada Lovelace，48 GB GDDR6，864 GB/s，FP8 dense 237 TFLOPS）在 27B 级 Dense 模型上
单卡即可容纳 FP8 权重（28.96 GB）。但长上下文与低延迟需求会推动双卡部署，
此时有两种策略：**张量并行（TP=2）** 与 **双副本（两卡各跑一个 TP=1 实例）**。

选择依据取决于 prefill 与 decode 各自的扩展效率。在无 NVLink、无 P2P 的 PCIe 直通环境中，
这两者的扩展行为并不相同，也并非常识。因此本文围绕三个问题设计实验：

- **Q1**：DFlash2 的收益有多大，作用在哪个阶段？
- **Q2**：TP=2 相对 TP=1 在 prefill 与 decode 上的收益与代价各是多少？
- **Q3**：热降频是否会改变上述结论？

## 2. 实验环境

**表 1　硬件与软件配置**

| 类别 | 项目 | 配置 |
| --- | --- | --- |
| 计算 | GPU | 4 × NVIDIA L20（48 GB GDDR6），实验仅使用 **卡 2、卡 3** |
| | 互联 | 无 NVLink；`nvidia-smi topo -m` 全为 `PHB`，`topo -p2p r/w` 全为 `NS` |
| | 形态 | VMware 虚拟机内 PCI 直通，驱动 595.99.02，IOMMU 组数为 0 |
| | 主机 | 22 核 / 251 GB |
| 软件 | 推理引擎 | SGLang 0.5.19.dev498（Python 3.13） |
| | 模型 | Qwen3.8-27B-FP8，27.78B 参数，64 层（48 Gated DeltaNet + 16 Gated Attention），权重 28.96 GB |
| | 草稿模型 | Qwen3.8-27B-DFlash2，3.6 GB，5 层块扩散 draft |
| | 备选引擎 | vLLM 0.27.1 **不支持**该草稿权重（仅支持 `DFlashDraftModel` v1），故未采用 |
| 散热 | 监控 | 服务器 iBMC（Redfish 接口）+ `gpu-fan-watch` 看门狗（5 s 采样） |

**表 2　服务启动参数**

| 参数 | 值 |
| --- | --- |
| `--tp` | 2（主力）／1（对照） |
| `--context-length` | 65,536 |
| `--mem-fraction-static` | 0.85 |
| `--max-running-requests` | 16（TP=2）／8（TP=1） |
| `--speculative-algorithm` | `DFLASH`，`num-draft-tokens=8` |
| 其他 | `--reasoning-parser qwen3`、`--tool-call-parser qwen3_coder`、chunked prefill 4096 |

## 3. 方法

### 3.1 指标定义

所有请求以流式方式发起，逐 token 打点：

$$
\mathrm{TTFT} = t_{\text{first}} - t_{\text{send}} \tag{1}
$$

$$
R_{\text{decode}} = \frac{N_{\text{out}} - 1}{t_{\text{last}} - t_{\text{first}}} \tag{2}
$$

$$
\mathrm{MFU} = \frac{R_{\text{prefill}} \cdot 2P}{P_{\text{peak}}},\qquad P_{\text{peak}} = 237\ \mathrm{TFLOPS/卡} \tag{3}
$$

其中 $P = 27.78\mathrm{B}$，Dense 模型每 token 约需 $2P = 55.6$ GFLOP；
prefill 吞吐由 $N_{\text{in}}/\mathrm{TTFT}$ 折算。

### 3.2 测量协议

四项控制保证可比性：

1. **`ignore_eos = true`**：强制生成 4096 token，消除生成长度差异造成的方差；
2. **随机前缀**：每条请求前置随机串以规避 prefix cache。若不处理，同结构长 prompt 会命中缓存，
   TTFT 由 35 s 降至 0.3 s，测得的将不是 prefill；
3. **`temperature = 0`**：贪心解码，与官方推荐一致，保证可复现；
4. **单请求（C = 1）**：排除排队与批处理效应。

输入规模取 379 / 8,975 / 13,975 / 38,973 token 四档。
全部对照实验均在**风扇已接管**的稳态下进行，避免热降频污染（见 4.4）。

## 4. 结果

**表 3　TP=2 + DFlash2（风扇接管稳态）**

| 输入 token | TTFT (s) | prefill (tok/s) | decode (tok/s) | e2e (tok/s) | 接受长度 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 374 | 0.474 | 789 | 45.3 | 45.1 | 2.03 |
| 8,975 | 7.885 | 1,138 | 50.5 | 46.1 | 2.40 |
| 13,979 | 12.928 | 1,081 | 45.7 | 39.9 | 2.50 |
| 38,973 | 35.825 | 1,088 | **59.7** | 39.2 | 4.23 |

**表 4　消融一：投机解码（同工况，TP=2）**

| 输入 token | 自回归 | DFlash2 | 加速比 | 接受长度 |
| ---: | ---: | ---: | ---: | ---: |
| 379 | 31.3 | 45.3 | **1.45×** | 2.03 |
| 13,975 | 31.1 | 45.7 | **1.47×** | 2.50 |
| 38,972 | 30.0 | 59.7 | **1.99×** | 4.23 |

两种配置的 prefill 一致（38,972 token：1,076 vs 1,088 tok/s），
验证了**投机解码只影响生成阶段**这一预期。

**表 5　消融二：并行度（DFlash2）**

| 输入 token | TP=1 TTFT | TP=1 prefill | TP=2 TTFT | TP=2 prefill | 差距 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| ≈8,976 | **2.955 s** | **3,038 tok/s** | 7.885 s | 1,138 tok/s | 2.67× |
| ≈18,975 | 6.659 s | 2,850 tok/s | — | — | — |

TP=1 时受单卡显存限制，上下文上限约 **38.8K**，无法覆盖 39K 输入；
TP=1 的 decode 为 33.2 tok/s。

**表 6　与理论上限对照（prefill）**

| 配置 | 实测 | 等效算力 | 峰值 | MFU |
| --- | ---: | ---: | ---: | ---: |
| TP=1（单卡） | 3,038 tok/s | 169 TFLOPS | 237 TFLOPS | **71%** |
| TP=2（双卡） | 1,088 tok/s | 60 TFLOPS | 474 TFLOPS | **13%** |
| 理论（100% MFU） | 4,266 tok/s | — | — | — |

**表 7　decode 的带宽 roofline 与实测**（每 token 读全部权重，$864$ GB/s/卡）

| 配置 | 每卡读权重 | roofline | 自回归实测 | DFlash2 实测 |
| --- | ---: | ---: | ---: | ---: |
| 单卡 | 29.0 GB | 29.9 tok/s | — | 33.2 tok/s |
| 双卡 TP=2 | 14.5 GB | 59.6 tok/s | 30–31 tok/s（≈52%） | 45–60 tok/s（≈75–100%） |

**表 8　热工况对测量的影响**（同一 4×4096 token 连续负载）

| 条件 | 峰值温度 | ≥80 °C 采样 | thermal slowdown | 风扇 |
| --- | ---: | ---: | ---: | ---: |
| 看门狗关闭（仅观测） | 87 °C | 116 / 280 | **80 次** | 5640 RPM（BMC 自动） |
| 看门狗开启 | **79 °C** | 0 | **0 次** | 7920 RPM（Manual 60%） |

## 5. 讨论

### 5.1 为什么 TP=2 反而拖慢 prefill

Prefill 是算力密集型，TP=2 理论上应接近线性加速，实测反向。原因是**两卡之间没有 P2P**：
每层需两次 allreduce（注意力后、MLP 后），64 层共 128 次；由于
`can_device_access_peer = False`，数据必须经 host 内存中转，无法走 GPU 直连。

量级估算：4096 token 的隐藏层激活为 $4096 \times 5120 \times 2\,\mathrm{B} \approx 42$ MB，
经 host 中转的有效带宽约 10 GB/s，单次 allreduce ≥ 4 ms，128 次 ≥ 0.5 s；
而 4096 token 的计算量约 0.4 s（按峰值计）。同步开销与计算同量级，可解释实测的 2.67× 差距。
NCCL 在启动日志中亦明确回退：

```text
Setup Custom allreduce failed with CUDART error: peer access is not supported
```

结论：该机器上**多卡 TP 只适合 decode 密集型负载**。

### 5.2 为什么 decode 没有打满带宽

自回归 decode 只有 roofline 的约 52%。原因是该模型为**混合线性注意力**结构：
48 层 Gated DeltaNet 的状态更新是顺序递推，受延迟而非带宽约束，
因此每步时间无法完全被权重读取掩盖。

投机解码改变了这一点：一次前向可验证 8 个草稿 token 并接受 2.0–4.2 个，
把每步的固定开销摊薄，等效吞吐升至 45–60 tok/s（表 7）。
单卡 33.2 tok/s 甚至超过单卡 roofline（29.9)，原因相同。

### 5.3 接受长度是吞吐方差的主因

表 3 中 decode 随输入增长而升高（45.3 → 59.7），并非温度或缓存效应，
而是接受长度由 2.03 增至 4.23。**报告吞吐时必须同时给出 `accept_length`**，
否则同一模型、同一硬件可产生 ±20% 的"差异"。

### 5.4 与外部基准的一致性

社区对同一 FP8 权重在**单张 L20** 上的公开测试（vLLM/SGLang，C=1 冷请求）给出：

| 上下文 | p95 TTFT | 折算 prefill |
| --- | ---: | ---: |
| 32K | 12.44–12.68 s | ≈2,550 tok/s |
| 64K | 30.45–30.58 s | ≈2,110 tok/s |
| 128K | 82.72–82.79 s | ≈1,570 tok/s |

本文 TP=1 实测 2,850–3,038 tok/s，与之同量级且略优，
说明硬件与模型本身无异常，TP=2 的退化确由并行策略导致。

## 6. 结论

1. **投机解码值得开**：DFlash2 在 decode 上带来 1.45–1.99× 提速，prefill 无代价。
2. **prefill 不要用 TP=2**：无 P2P 环境下双卡 prefill 仅约单卡的 37%（9K 输入：1,138 vs 3,038 tok/s）。
3. **decode 用 TP=2**：单卡 33.2 tok/s，双卡 45–60 tok/s；自回归路径约为带宽 roofline 的一半，
   开启投机解码后接近 roofline。
4. **散热必须接管**：风扇看门狗关闭时负载会将 GPU 顶到 87 °C 并触发 80 次降频，
   该状态下测得的吞吐不代表硬件能力。

## 7. 局限性

- 全部为 **C=1 单请求延迟**测试，未覆盖并发吞吐（服务端上限 16 并发，批处理效应未测）。
- 输入为合成词表构造，非真实业务分布；接受长度对文本内容敏感，线上值可能偏离 2.0–4.2。
- 仅评测一种量化格式（FP8 W8A8 block 128×128）。SGLang 缺少 L20 专用 GEMM 调优配置，
  日志反复出现 `Using default W8A8 Block FP8 kernel config`，prefill 仍有优化空间。
- 未测试视觉/多模态路径（权重含视觉编码器，本文以纯文本运行）。
- 双副本（TP=1 × 2）方案的聚合吞吐为推算值（2 × 单实例），未实测。

## 8. 部署建议

**表 9　按场景选型**

| 场景 | 配置 | 预期性能 |
| --- | --- | --- |
| 长上下文、首字延迟敏感 | **TP=1 × 2 副本**（卡 2、卡 3 各一实例） | prefill 3,038 tok/s、decode 33 tok/s，两实例合计 ≈6k prefill tok/s |
| 单请求生成速度优先 | **TP=2 + DFlash2** | decode 45–60 tok/s，prefill 1,088 tok/s |
| 单请求需 64K 上下文 | TP=2（TP=1 上限 ≈38.8K） | prefill 1,088 tok/s |
| Prefill 与 Decode 均需 | P/D 分离：prefill 池 TP=1，decode 池 TP=2 | 需额外工程改造 |

---

## 附录 A　复现步骤

```bash
# 双卡 TP=2 + DFlash2（表 3 配置）
bash code/start_tp2_dflash.sh

# 自回归基线（表 4 对照）
bash code/start_tp2_baseline.sh

# 单卡 TP=1（表 5 对照）
bash code/start_tp1_dflash.sh

# 压测：--unique-prompt 规避 prefix cache，--max-tokens 4096 且客户端强制 ignore_eos
python3 code/bench_llm.py --cases 2000,8000 --max-tokens 4096 --unique-prompt
```

服务冷启动约 4 分钟；日志停在 `Capturing num tokens/batches` 属首次 JIT 编译（首个 batch 约 2–3 分钟）。

## 附录 B　测试代码

| 文件 | 作用 |
| --- | --- |
| `code/bench_llm.py` | 流式压测客户端：TTFT / decode / e2e / 接受长度采集，SSE 解析，`ignore_eos` 与随机前缀开关 |
| `code/start_tp2_dflash.sh` | TP=2 + DFlash2 启动脚本（含 `ninja` PATH 修正） |
| `code/start_tp1_dflash.sh` | TP=1 对照启动脚本 |
| `code/start_tp2_baseline.sh` | 自回归基线启动脚本 |

核心打点逻辑：

```python
for raw in resp:                       # 逐条 SSE
    obj = json.loads(line[5:])
    for ch in obj.get("choices") or []:
        delta = ch.get("delta") or {}
        piece, reason = delta.get("content"), delta.get("reasoning_content")
        if piece or reason:            # 思考块与正文都计入
            now = time.monotonic()
            if ttft is None:           # 首个 token 即 TTFT
                ttft, t_first = now - t0, now
            t_last = now
```

## 附录 C　原始数据

| 文件 | 内容 |
| --- | --- |
| `data/tp2_dflash_fan_on.csv` | 表 3 |
| `data/tp2_baseline_autoregressive.csv` | 表 4 基线 |
| `data/tp1_dflash.csv` | 表 5 |
| `data/tp2_dflash_fan_off.csv` | 早期未接管热态结果（表 8 对照） |
| `data/thermal.csv` | 表 8（来自 `/var/log/gpu-fan-watch/watch.jsonl`） |

## 参考文献

1. NVIDIA L20 规格：<https://www.techpowerup.com/gpu-specs/l20.c4206>
2. 阿里云 GPU 实例（L20）参数：<https://www.alibabacloud.com/help/en/ecs/user-guide/overview-of-instance-families>
3. verl `flops_counter.py`（L20 BF16 = 119.5 TFLOPS）：<https://github.com/verl-project/verl/blob/c179476754150a5384f96d56b622a8f6330d2c04/verl/utils/flops_counter.py>
4. Qwen3.8-27B Day 0：vLLM 与 SGLang 测试记录（单卡 L20 基准）：<https://github.com/runzhliu/aik8s/blob/main/translations/en/ai-k8s/practices/qwen38-27b-day0.md>
