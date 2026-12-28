# 工程导航

[返回首页](../README.md) · [完整研究报告](../reports/nx_fpga_technical_report_20261215/组会汇报.md) · [NX 冻结结果](../fpga_accel/system_redesign/artifacts/final_eval_score_r1/RESULT_CN.md)

从仓库根目录执行下列命令。历史报告中的绝对路径指向原实验机；其中的“下一步”是写报告当天的安排。新读者不必按日期逐一重做。

## 1. 先检查哪些数字可以复算

| 想核对的内容 | 数据 | 代码和边界 |
|---|---|---|
| NX 五种运行方式的延迟、能量 | [逐次记录](../fpga_accel/system_redesign/artifacts/final_eval_score_r1/timing_energy.csv) | [检查脚本](../scripts/check_published_results.py) 核对每种方法的 64 个相同样例、每例 3 次正式运行和统计量。原生路径无法可靠分开的阶段留空，不把空白当作 0 ms。 |
| VSR 正确率 | [答对题数、得失及区间](../fpga_accel/system_redesign/artifacts/final_eval_score_r1/RESULT.json) | 按答对题数除以 1,182。未发布测试答案与逐题预测，无法从头重判。原生与默认方案配对后，4 题由错变对，1 题由对变错。 |
| 值不值得跨板传输 | [各切分方式的字节数与预算](../fpga_accel/system_redesign/artifacts/pcie_gen2_review_r1/paths.csv) | [复算脚本](../fpga_accel/system_redesign/pcie_gen2_review.py) 用字节数除以假设的有效带宽。剩余时间还要容纳供数、其他算子与调度，不是节省的时间。 |

Python 3.10+，默认仅用标准库。第三项单元测试需要操作系统允许本地 socketpair。所有命令都不启动真实模型或访问开发板。

```bash
python3 -B scripts/check_published_results.py
python3 -B fpga_accel/system_redesign/pcie_gen2_review.py
python3 -B -m unittest discover -s fpga_accel/kv_handoff -p test_protocol.py
python3 -B -m unittest discover -s fpga_accel/sparse_q8_research -p test_buffering.py
```

另有 7 项视觉选组测试，仅需安装了 PyTorch 的 CPU 环境：

```bash
python3 -B -m unittest discover -s selector_research_runs/2026-11-02-stage-rule-diagnostic -p test_selection.py
```

**重绘插图（可选）**：在有 Pycairo、Noto Serif CJK SC、Liberation Serif 和 DejaVu Serif 的环境，运行 `python3 -B reports/nx_fpga_technical_report_20261215/src/figures.py`。它会在同级报告的 `figures/` 下重写 PNG、生成 SVG，建议在单独副本里运行。图 3、4 使用上面的计时表，图 7 按整数中点取样重建 8×11 网格的示例。其余结构图与算例见[绘图源码](../reports/nx_fpga_technical_report_20261215/src/figures.py)。

## 2. 从 NX 的推理入口读起

以单图单问为例，从 [system_redesign](../fpga_accel/system_redesign/) 的 C++ 主函数读起。此处发布的是推理核心和算子实验，不是包含模型的安装包。

| 文件 | 作用 |
|---|---|
| [edge_release.cpp](../fpga_accel/system_redesign/edge_release.cpp) | 主程序读取运行配置和单次请求，串起视觉编码、图文预填充、生成和计时。 |
| [prefix_cache.cpp](../fpga_accel/system_redesign/prefix_cache.cpp) | 验证能否复用输入开头的上下文。只有模板及对应词元相同才可复用；开头 4 个词元来自本次模板。 |
| [mmq_route_runtime.cpp](../fpga_accel/system_redesign/mmq_route_runtime.cpp) 和 [export_vision_ffn.cpp](../fpga_accel/system_redesign/export_vision_ffn.cpp) | 按形状选择 GPU 矩阵计算路径，准备半精度视觉 FFN 权重副本。 |
| [vision_graph_compaction.cpp](../fpga_accel/system_redesign/vision_graph_compaction.cpp) | 在视觉网络内部压缩后续处理的位置数。K32 表示保留 32 组，不是每幅图都保留固定百分比。 |
| [ffn_tile_cost_probe.cpp](../fpga_accel/system_redesign/ffn_tile_cost_probe.cpp) 和 [算子结果](../fpga_accel/system_redesign/artifacts/nx_ffn_tile_cost_r1/RESULT_CN.md) | 检查少算几个词元后 GPU 是否真的少执行一个矩阵块。单层结果不直接换算成整机加速比。 |
| [ffn_model_refill_registry.h](../fpga_accel/system_redesign/ffn_model_refill_registry.h) 和 [qwen3vl_model_refill.cpp](../fpga_accel/system_redesign/qwen3vl_model_refill.cpp) | 控制预填充时的前馈层计算范围，比较精确计算和近似回填。 |

计时表里的 `native_q8` 是未优化基线，`quality_first` 是默认优化方案，`early_k32` 是均匀裁剪。另两档 `latency_quality_tradeoff` 和 `latency_first` 进一步用逐维缩放和偏置近似部分语言 FFN 输出，前者让 8 层保持完整计算，后者在更多层使用近似。固定配置只对已验证的输入形状启用近似，其余保留完整计算。

**真机重跑需要准备什么？** 原环境使用 Jetson Xavier NX、CUDA 版 llama.cpp、Q8_0 GGUF、对应视觉模型和派生权重。涉及 llama.cpp 的改编源码沿用[上游许可](LLAMA_CPP_LICENSE.txt)。需按模型与数据集各自的条款获取。这里不分发实验机的运行配置、管理程序和可执行库。

主程序依次接收模型文件路径、运行资源目录、请求文件和新的输出目录。资源目录需含指向视觉模型的 `RUNTIME.json` 以及逐维系数 `affine_layers.f32` 等。请求含 `image`、`prompt`、`profile`、`max_new_tokens`、`warmup`、`repeats`。复核已有结论只需第 1 节命令。

## 3. FPGA 各目录对应哪一步

| 问题 | 入口 | 已验证到哪里 |
|---|---|---|
| 能否在 ZCU102 本地启动？ | [早期部署](../deployment/README.md) | 处理器端（PS，ARM）环境、启动与基础推理实验。与可编程逻辑（PL）加速分开看。 |
| 如何接续 NX 的生成？ | [KV 接口](../fpga_accel/kv_handoff/KV_INTERFACE_CN.md)、[协议](../fpga_accel/kv_handoff/protocol.py)、[结果](../fpga_accel/kv_handoff/REPORT_CN.md) | KV 是注意力保存的键和值。NX 独立进程恢复后可继续生成；还没有证明 FPGA 可完整接替解码。 |
| 解码矩阵核是否能跑到目标频率？ | [六通道 HLS](../fpga_accel/q8q8_gemv_stream6_hls/)、[系统集成](../fpga_accel/q8q8_stream6_system/build_system.tcl)、[实现报告](../fpga_accel/q8q8_stream6_system/REPORT_CN.md) | 六通道矩阵核和最小 PS 系统通过 200 MHz 布局布线。六通道是并行计算和访存路径，不是六份独立 DDR 带宽。 |
| 怎样减少读权重的等待？ | [DDR 探针](../fpga_accel/ddr_read_probe/)、[双缓冲](../fpga_accel/sparse_q8_research/buffering.py)、[2:4 压缩](../fpga_accel/sparse_q8_research/sparse24.py)、[结果](../fpga_accel/sparse_q8_research/BUFFER_AND_PRUNING_FOLLOWUP_CN.md) | 双缓冲让传输和计算重叠，剪枝减少传输量。仿真周期、内存带宽假设和实测时间需分别看。 |
| 如何切分视觉编码？ | [代价复核](2026-11-28-NX_FPGA_COST_REVIEW_CN.md)、[稠密矩阵核](../fpga_accel/fpga_autonomous/phase2_dense/)、[注意力接口](../fpga_accel/fpga_autonomous/phase3_mass_integration_r6/INTERFACE_R2_CN.md) | 保留 RTL（电路描述）、测试与综合脚本。[验收记录](../fpga_accel/fpga_autonomous/closeout_20261207_r1/README.md) 说明哪些输入由仿真回放、哪些仍待接入。 |
| 能否把同一层一部分交给 FPGA？ | [研究报告第 5、6 节](../reports/nx_fpga_technical_report_20261215/组会汇报.md) | 分别按词元或中间通道拆分。需要比较两条并行支路中较慢的一条，再加无法重叠的准备与合并时间。电脑端的第 15 层完整工程不在此快照中。 |

硬件目录保留代表性设计版本，不含所有过渡版本、生成的 IP、存储初始化数据、仿真波形或工程缓存。HLS 是将 C/C++ 转成硬件描述的高层综合；Tcl 用于在对应版本的 Vivado/Vitis 中建工程、综合与布局布线。真实工程需要匹配的工具、器件支持、许可和测试向量。缺少这些条件时先读报告，不能把局部仿真当作板端结果。

## 4. 为什么保留没有带来收益的尝试

[评测代码](../evaluation/README.md) 和 [选择器历史实验](../selector_research_runs/) 记录了缩图、均匀取样、按问题打分和渐进式选组的比较。目录名采用“日期-实验名称”。本次归档精选了[问题适配器的计算过程](../selector_research_runs/2026-10-23-query-adapter-gate/mechanism.py)、单轮训练结果和阶段选组代码。脚本可能依赖此前未发布的特征、数据划分或中间产物。

- [早期选择器硬件](../fpga_accel/token_selector_hls/)：尝试用规则的空间位置和固定数量的视觉组，稳定硬件输入大小。
- [问题引导的单轮训练](../selector_research_runs/2026-10-25-query-single-epoch/REPORT_CN.md)：冻结主模型，只训练视觉适配器。同一适配器在 243 道开发题上按问题选组答对 170 题，均匀选组答对 172 题。因此没有把这版学习型选择器作为最终默认。
- [后续选组规则](../selector_research_runs/2026-11-02-stage-rule-diagnostic/selection.py) 与 [阶段模型](../selector_research_runs/2026-11-02-stage-rule-diagnostic/stage_model.py)：供检查何时裁剪、哪些图像信息丢失。开发集实验不能与首页的最终测试分数合并。
- [解码方案对比](../fpga_accel/real_decode_validation/RECOVLM_COMPARISON_CN.md) 和 [创新性复核](MAIN_INNOVATION_SCREEN_20261207_CN.md)：记录改用其他平台或模型后，哪些带宽与算法结论不能直接照搬。

新实验先固定输入、对照方式和计时边界。比较双板时须计入数据准备、传输、等待、合并与两块板的能量，不用最终测试答案选择参数。
