# RoboBrain2.5-4B 边缘推理优化与 FPGA 异构加速研究

本项目以 [RoboBrain2.5-4B](https://huggingface.co/BAAI/RoboBrain2.5-4B) 视觉语言模型为研究对象，研究在保留 Q8 量化权重的条件下，降低单图问答的推理时延和能耗。实验平台为 NVIDIA Jetson Xavier NX 和 Xilinx ZCU102。

## 研究内容与进展

Jetson Xavier NX 独立完成视觉编码、图文预填充和逐词元解码。软件优化包括复用相同的输入前缀、合并同一请求的图文输入，以及根据矩阵尺寸选择 GPU 计算程序。默认方案保留全部视觉词元。

在 VSR 图像空间关系判断任务中，NX 单板优化将平均完整短答时延由 **1,559.5 ms 降至 984.3 ms**，每次回答的模块能耗估计值由 **23.15 J 降至 14.55 J**。预选的 1,182 道题中，原生与优化方案的正确率分别为 76.31% 和 76.57%。时延与能耗另取其中 64 张图测量。

ZCU102 部分研究了三种分工：解码阶段的权重读取与矩阵运算、视觉编码阶段的注意力计算，以及图文预填充阶段的前馈网络分片。现有结果包括局部电路仿真、部分设计的布局布线和板间传输估算。双板系统的端到端加速比与能耗仍待实测。

## 实验板卡配置

| 板卡 | 本项目使用的配置 |
|---|---|
| NVIDIA Jetson Xavier NX | 使用 128 GB 高速 microSD 卡作为系统盘，登录用户名为 `zhaoxiangyu`。 |
| Xilinx ZCU102 | 处理系统（PS）端已扩容至 16 GB DDR4。 |

## 工程目录

| 模块 | 主要文件与用途 |
|---|---|
| NX 推理 | [system_redesign](fpga_accel/system_redesign/) 中的 [edge_release.cpp](fpga_accel/system_redesign/edge_release.cpp) 是优化版推理入口。[vision_graph_compaction.cpp](fpga_accel/system_redesign/vision_graph_compaction.cpp) 实现视觉词元裁剪对照。 |
| 视觉词元选择 | [selector_research_runs](selector_research_runs/) 收录问题引导选组、均匀采样及训练对照；[token_selector_hls](fpga_accel/token_selector_hls/) 保存早期硬件原型。 |
| 解码与存储 | [kv_handoff](fpga_accel/kv_handoff/) 验证注意力缓存的导出和恢复；[ddr_read_probe](fpga_accel/ddr_read_probe/) 提供 DDR 读取带宽测试电路。 |
| 矩阵加速器 | [q8q8_gemv_stream6_hls](fpga_accel/q8q8_gemv_stream6_hls/) 实现六通道矩阵向量乘法核；[q8q8_stream6_system](fpga_accel/q8q8_stream6_system/) 提供系统集成脚本；[sparse_q8_research](fpga_accel/sparse_q8_research/) 收录双缓冲与 2:4 结构化剪枝实验。 |
| 视觉编码电路 | [phase2_dense](fpga_accel/fpga_autonomous/phase2_dense/) 包含稠密矩阵运算电路和测试；[phase3_mass_integration_r6](fpga_accel/fpga_autonomous/phase3_mass_integration_r6/) 包含注意力概率计算与缓存控制电路。 |
| 第 15 层前馈分片 | [layer15_ffn_shard](fpga_accel/fpga_autonomous/layer15_ffn_shard/) 收录 NX 输入行对照、9,472＋256 通道分片、RTL、PS/DMA、布局布线及联合回放。 |
| 视觉注意力硬件对照 | [attention_2018_3](fpga_accel/fpga_autonomous/attention_2018_3/) 保存共享稠密阵列、QK/PV、Softmax、概率缓存和常驻 K/V 的 Vivado 2018.3 资料。 |
| 部署与评测 | [deployment](deployment/) 保存 ZCU102 处理器端的部署工程；[evaluation](evaluation/) 和 [configs](configs/) 保存评测程序与实验配置。 |
| 实验记录 | [NX 实测数据](fpga_accel/system_redesign/artifacts/final_eval_score_r1/) 包含逐次计时与评分汇总；[板间通信分析](fpga_accel/system_redesign/artifacts/pcie_gen2_review_r1/) 包含各分工方案的传输量与时间预算。 |

### 服务器本地路径

服务器上的发布分支 `research/nx-fpga-release` 位于 `/home/zhaoxiangyu/Documents/RoboBrain_FPGA_Acc/`。查看本页列出的源码、硬件工程和实验结果，或运行下文的复核命令时，请使用这个目录。

<details>
<summary>各模块和主要文件的绝对路径</summary>

| 工程或文件 | 服务器绝对路径 |
|---|---|
| NX 推理入口 | `/home/zhaoxiangyu/Documents/RoboBrain_FPGA_Acc/fpga_accel/system_redesign/edge_release.cpp` |
| 视觉词元裁剪 | `/home/zhaoxiangyu/Documents/RoboBrain_FPGA_Acc/fpga_accel/system_redesign/vision_graph_compaction.cpp` |
| 选择器训练与对照实验 | `/home/zhaoxiangyu/Documents/RoboBrain_FPGA_Acc/selector_research_runs/` |
| 选择器 HLS 原型 | `/home/zhaoxiangyu/Documents/RoboBrain_FPGA_Acc/fpga_accel/token_selector_hls/` |
| KV 缓存交接 | `/home/zhaoxiangyu/Documents/RoboBrain_FPGA_Acc/fpga_accel/kv_handoff/` |
| DDR 读取带宽测试 | `/home/zhaoxiangyu/Documents/RoboBrain_FPGA_Acc/fpga_accel/ddr_read_probe/` |
| 六通道矩阵核 | `/home/zhaoxiangyu/Documents/RoboBrain_FPGA_Acc/fpga_accel/q8q8_gemv_stream6_hls/` |
| 六通道系统集成 | `/home/zhaoxiangyu/Documents/RoboBrain_FPGA_Acc/fpga_accel/q8q8_stream6_system/` |
| 双缓冲与结构化剪枝 | `/home/zhaoxiangyu/Documents/RoboBrain_FPGA_Acc/fpga_accel/sparse_q8_research/` |
| 视觉编码矩阵电路 | `/home/zhaoxiangyu/Documents/RoboBrain_FPGA_Acc/fpga_accel/fpga_autonomous/phase2_dense/` |
| 注意力计算与缓存控制 | `/home/zhaoxiangyu/Documents/RoboBrain_FPGA_Acc/fpga_accel/fpga_autonomous/phase3_mass_integration_r6/` |
| 第 15 层 FFN 分片 | `/home/zhaoxiangyu/Documents/RoboBrain_FPGA_Acc/fpga_accel/fpga_autonomous/layer15_ffn_shard/` |
| 视觉注意力硬件对照 | `/home/zhaoxiangyu/Documents/RoboBrain_FPGA_Acc/fpga_accel/fpga_autonomous/attention_2018_3/` |
| ZCU102 处理器端部署 | `/home/zhaoxiangyu/Documents/RoboBrain_FPGA_Acc/deployment/` |
| 评测程序 | `/home/zhaoxiangyu/Documents/RoboBrain_FPGA_Acc/evaluation/` |
| 实验配置 | `/home/zhaoxiangyu/Documents/RoboBrain_FPGA_Acc/configs/` |
| NX 逐次计时与能耗 | `/home/zhaoxiangyu/Documents/RoboBrain_FPGA_Acc/fpga_accel/system_redesign/artifacts/final_eval_score_r1/timing_energy.csv` |
| 板间通信分析 | `/home/zhaoxiangyu/Documents/RoboBrain_FPGA_Acc/fpga_accel/system_redesign/artifacts/pcie_gen2_review_r1/REPORT_CN.md` |
| 工程指南 | `/home/zhaoxiangyu/Documents/RoboBrain_FPGA_Acc/docs/ENGINEERING_GUIDE_CN.md` |
| 组会汇报 | `/home/zhaoxiangyu/Documents/RoboBrain_FPGA_Acc/reports/nx_fpga_technical_report_20261215/组会汇报.md` |

</details>

原始开发目录为 `/home/zhaoxiangyu/Documents/Codex/2026-07-20-home-zhaoxiangyu-robobrain2-5-xilinx-zcu102/`，保留了未纳入发布分支的实验记录和构建文件。第 15 层 FFN 分片和视觉注意力硬件对照两项工程请从上表所列的发布目录查阅。

### Jetson Xavier NX 板端工程目录

NX 上的工程根目录为 `/home/zhaoxiangyu/RoboBrain2.5/fpga_accel/jetson_q8/`。服务器保存源码和汇总结果，NX 上另存有模型权重、编译好的程序和逐次推理记录。

单图推理从 `experiments/edge_release_r1/edge_release.py` 启动，脚本检查模型文件和可用内存后调用 `edge_infer`。VSR 批量评测由 `final_eval_runner.py` 调用 `edge_batch`。两个可执行文件都在 `reports/` 下，`build/bin/` 中的通用程序用于早期测试。

<details>
<summary>NX 上的模型、程序和实验记录（绝对路径）</summary>

| 用途 | NX 板端绝对路径 |
|---|---|
| Q8 语言模型 | `/home/zhaoxiangyu/RoboBrain2.5/fpga_accel/jetson_q8/models/RoboBrain2.5-4B.Q8_0.gguf` |
| 原始 Q8 视觉模型 | `/home/zhaoxiangyu/RoboBrain2.5/fpga_accel/jetson_q8/models/RoboBrain2.5-4B.mmproj-Q8_0.gguf` |
| 优化版使用的视觉模型（前馈层权重为 FP16） | `/home/zhaoxiangyu/RoboBrain2.5/fpga_accel/jetson_q8/artifacts/vision_ffn_export_r2/vision_ffn_F16.gguf` |
| 单图推理脚本 | `/home/zhaoxiangyu/RoboBrain2.5/fpga_accel/jetson_q8/experiments/edge_release_r1/edge_release.py` |
| 单图推理源码 | `/home/zhaoxiangyu/RoboBrain2.5/fpga_accel/jetson_q8/experiments/edge_release_r1/edge_release.cpp` |
| 单图推理程序 | `/home/zhaoxiangyu/RoboBrain2.5/fpga_accel/jetson_q8/reports/edge_release_r1/edge_infer` |
| 单图运行配置 | `/home/zhaoxiangyu/RoboBrain2.5/fpga_accel/jetson_q8/experiments/edge_release_r1/RUNTIME.json` |
| 前馈层近似用的缩放系数和偏置 | `/home/zhaoxiangyu/RoboBrain2.5/fpga_accel/jetson_q8/experiments/edge_release_r1/affine_layers.f32` |
| 保留全部视觉词元的示例请求 | `/home/zhaoxiangyu/RoboBrain2.5/fpga_accel/jetson_q8/experiments/edge_release_r1/request_quality_first.json` |
| 批量推理源码 | `/home/zhaoxiangyu/RoboBrain2.5/fpga_accel/jetson_q8/experiments/edge_prediction_gate_r1/edge_batch.cpp` |
| 最终评测使用的批量推理程序 | `/home/zhaoxiangyu/RoboBrain2.5/fpga_accel/jetson_q8/reports/edge_prediction_gate_r1/edge_batch` |
| VSR 评测脚本 | `/home/zhaoxiangyu/RoboBrain2.5/fpga_accel/jetson_q8/experiments/final_eval_r1/final_eval_runner.py` |
| 功耗采集脚本 | `/home/zhaoxiangyu/RoboBrain2.5/fpga_accel/jetson_q8/experiments/final_eval_r1/final_power_observer.py` |
| 五种配置的答题、计时与功耗原始记录 | `/home/zhaoxiangyu/RoboBrain2.5/fpga_accel/jetson_q8/reports/final_eval_r1/` |
| 早期分阶段计时 | `/home/zhaoxiangyu/RoboBrain2.5/fpga_accel/jetson_q8/stage_profile/measurements.csv` |
| 第 15 层 FFN 按视觉词元拆分实验 | `/home/zhaoxiangyu/RoboBrain2.5/fpga_accel/jetson_q8/reports/layer15_visual_split_r1_20261211_r01/` |
| 第 15 层 FFN 门控与内容投影融合实验 | `/home/zhaoxiangyu/RoboBrain2.5/fpga_accel/jetson_q8/reports/layer15_gate_up_fusion_r1_20261211/` |

在 `reports/final_eval_r1/` 下，`quality_*` 目录保存 1,182 道题的回答，`timing_*` 目录保存 64 张图的计时和功耗记录。例如，不裁剪优化版的回答见 `quality_quality_first/answers.jsonl`，逐次耗时和功耗分别见 `timing_quality_first/runs.csv` 和 `timing_quality_first/power.jsonl`。各方案的汇总结果见[服务器端统计表](fpga_accel/system_redesign/artifacts/final_eval_score_r1/timing_energy.csv)。

</details>

<details>
<summary>在 NX 上运行一次单图示例</summary>

在 NX 终端执行以下命令。示例保留全部视觉词元，对同一张图片预热 1 次，再正式运行 3 次。

```bash
(
  set -e
  cd /home/zhaoxiangyu/RoboBrain2.5/fpga_accel/jetson_q8
  out=$(mktemp -d "$PWD/reports/single_image_XXXXXX")
  echo "结果目录：$out"
  python3 -B experiments/edge_release_r1/edge_release.py infer \
    --request experiments/edge_release_r1/request_quality_first.json \
    --out-dir "$out/result"
)
```

在新目录的 `result/` 下，`answers.jsonl` 保存回答，`runs.csv` 记录各阶段耗时。更换图片或问题时，将示例 JSON 复制到实验目录外，修改 `image`（NX 上的图片绝对路径）和 `prompt`，再把 `--request` 指向新文件。原示例文件参与完整性校验，请保留原件。

</details>

## 交接与复核

[工程指南](docs/ENGINEERING_GUIDE_CN.md) 说明源码依赖、构建条件和测试方法。[研究报告](reports/nx_fpga_technical_report_20261215/组会汇报.md) 给出实验设计、数据和硬件分析。根目录的 `CURRENT_STATUS.md` 与 `TODO.md` 保留早期开发记录。

在仓库根目录使用 Python 3.10 及以上版本运行以下命令，分别复核 NX 计时与能耗统计、板间通信预算。两项检查均使用已发布的数据，无需加载模型。

```bash
python3 -B scripts/check_published_results.py
python3 -B fpga_accel/system_redesign/pcie_gen2_review.py
```

本分支未包含模型权重、原始数据集、板端运行库和厂商生成的 IP。第 15 层分片的布局布线、NX 单板计时和双板条件复算可独立核查。真实激活、权重夹具与上板条件见各工程 README。
