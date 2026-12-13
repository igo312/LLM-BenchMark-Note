# LLM Benchmark Notes

大模型推理压测记录，一个被测对象一个目录：报告 + 可复现代码 + 原始数据。

## 报告索引

| 日期 | 目录 | 被测对象 | 硬件 |
| --- | --- | --- | --- |
| 2026-12-13 | [qwen-3.8-27-L20](qwen-3.8-27-L20/) | Qwen3.8-27B-FP8 + DFlash2（SGLang 0.5.19） | 2 × NVIDIA L20 |

## 每份报告包含

- `README.md`：报告正文（摘要 / 实验环境 / 方法 / 结果 / 讨论 / 结论 / 局限性 / 建议）
- `code/`：启动脚本与压测客户端，可直接复现
- `data/`：表格背后的原始 CSV

## 已有结论速查

- Qwen3.8-27B 在 2×L20 上：**prefill 用单卡（TP=1）快 2.67×，decode 用双卡（TP=2）快 1.5–2×**。
  根因是两卡间无 P2P（VMware 直通），TP 的 allreduce 走 host。

## 许可

内容（报告与数据）采用 [CC BY 4.0](LICENSE) 许可，转载、改编、商用均可，注明来源即可；
代码采用 [MIT](LICENSE) 许可。详见 [LICENSE](LICENSE)。
