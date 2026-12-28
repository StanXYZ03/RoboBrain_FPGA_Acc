# 工程导航

[返回首页](../README.md) · [完整研究报告](../reports/nx_fpga_technical_report_20261215/组会汇报.md) · [NX 实测结果](../fpga_accel/system_redesign/artifacts/final_eval_score_r1/RESULT_CN.md)

以下命令以仓库根目录为起点。历史报告中的环境与路径仅供查阅。

## 1. 实验数据与复核方法

| 复核项目 | 数据 | 统计方法 |
|---|---|---|
| NX 五种运行方式的延迟、能量 | [逐次记录](../fpga_accel/system_redesign/artifacts/final_eval_score_r1/timing_energy.csv) | [检查脚本](../scripts/check_published_results.py) 核对每种方法的 64 个相同样例、每例 3 次正式运行和统计量。原生路径无法可靠分开的阶段留空，不把空白当作 0 ms。 |
| VSR 正确率 | [答对题数、得失及区间](../fpga_accel/system_redesign/artifacts/final_eval_score_r1/RESULT.json) | 按答对题数除以 1,182。未发布测试答案与逐题预测，无法从头重判。原生与默认方案配对后，4 题由错变对，1 题由对变错。 |
| 板间传输预算 | [各切分方式的字节数与预算](../fpga_accel/system_redesign/artifacts/pcie_gen2_review_r1/paths.csv) | [复算脚本](../fpga_accel/system_redesign/pcie_gen2_review.py) 用字节数除以假设的有效带宽。剩余时间还要容纳供数、其他算子与调度，不是节省的时间。 |

Python 3.10+，默认仅用标准库。KV 协议测试需要操作系统允许本地 socketpair。所有命令都不启动真实模型或访问开发板。

```bash
python3 -B scripts/check_published_results.py
python3 -B fpga_accel/system_redesign/pcie_gen2_review.py
python3 -B -m unittest discover -s fpga_accel/kv_handoff -p test_protocol.py
python3 -B -m unittest discover -s fpga_accel/sparse_q8_research -p test_buffering.py
```

以下两组测试分别依赖 NumPy 和 PyTorch，均可在 CPU 上执行：

```bash
python3 -B -m unittest discover -s fpga_accel/sparse_q8_research -p test_sparse24.py
python3 -B -m unittest discover -s selector_research_runs/2026-11-02-stage-rule-diagnostic -p test_selection.py
```

**重绘插图（可选）**：在有 Pycairo、Noto Serif CJK SC、Liberation Serif 和 DejaVu Serif 的环境，运行 `python3 -B reports/nx_fpga_technical_report_20261215/src/figures.py`。它会在同级报告的 `figures/` 下重写 PNG、生成 SVG，建议在单独副本里运行。图 3、4 使用上面的计时表，图 7 按整数中点取样重建 8×11 网格的示例。其余结构图与算例见[绘图源码](../reports/nx_fpga_technical_report_20261215/src/figures.py)。

## 2. NX 推理程序

[system_redesign](../fpga_accel/system_redesign/) 包含固定配置的推理程序、各阶段的算子实验和运行记录。

| 文件 | 作用 |
|---|---|
| [edge_release.cpp](../fpga_accel/system_redesign/edge_release.cpp) | 主程序读取运行配置和单次请求，执行视觉编码、图文预填充、生成和计时。 |
| [prefix_cache.cpp](../fpga_accel/system_redesign/prefix_cache.cpp) | 验证能否复用输入开头的上下文。复用前须确认模板前缀及词元一致；开头 4 个词元来自本次模板。 |
| [mmq_route_runtime.cpp](../fpga_accel/system_redesign/mmq_route_runtime.cpp) 和 [export_vision_ffn.cpp](../fpga_accel/system_redesign/export_vision_ffn.cpp) | 按形状选择 GPU 矩阵计算路径，准备半精度视觉 FFN 权重副本。 |
| [vision_graph_compaction.cpp](../fpga_accel/system_redesign/vision_graph_compaction.cpp) | 在视觉网络内部压缩后续处理的位置数。K32 表示保留 32 组，不是每幅图都保留固定百分比。 |
| [ffn_tile_cost_probe.cpp](../fpga_accel/system_redesign/ffn_tile_cost_probe.cpp) 和 [算子结果](../fpga_accel/system_redesign/artifacts/nx_ffn_tile_cost_r1/RESULT_CN.md) | 检查少算几个词元后 GPU 是否真的少执行一个矩阵块。单层结果不直接换算成整机加速比。 |
| [ffn_model_refill_registry.h](../fpga_accel/system_redesign/ffn_model_refill_registry.h) 和 [qwen3vl_model_refill.cpp](../fpga_accel/system_redesign/qwen3vl_model_refill.cpp) | 控制预填充时的前馈层计算范围，比较精确计算和近似回填。 |

计时表里的 `native_q8` 是未优化基线，`quality_first` 是默认优化方案，`early_k32` 是均匀裁剪。另两档 `latency_quality_tradeoff` 和 `latency_first` 进一步用逐维缩放和偏置近似部分语言 FFN 输出，前者让 8 层保持完整计算，后者在更多层使用近似。固定配置只对已验证的输入形状启用近似，其余保留完整计算。

**运行依赖。** 原环境使用 Jetson Xavier NX、CUDA 版 llama.cpp、Q8_0 GGUF、对应视觉模型和派生权重。涉及 llama.cpp 的改编源码沿用[上游许可](LLAMA_CPP_LICENSE.txt)。需按模型与数据集各自的条款获取。这里不分发实验机的运行配置、管理程序和可执行库。

编译时，`edge_release.cpp` 与 [视觉特征整理实现](../fpga_accel/system_redesign/artifacts/edge_release_r1/package/qwen3vl_fixed_compaction.cpp)、`vision_graph_compaction.cpp` 一起链接到对应版本的 llama.cpp 静态库。程序内部已实现矩阵路由拦截，使用链接选项 `-Wl,--wrap=_Z24ggml_cuda_should_use_mmq9ggml_typeill`。独立实验 `mmq_route_runtime.cpp` 使用[路由策略头文件](../fpga_accel/system_redesign/mmq_route_policy.h)，与主程序定义了同名拦截函数，两者分开编译。

主程序依次接收模型文件路径、运行资源目录、请求文件和新的输出目录。资源目录需含指向视觉模型的 `RUNTIME.json` 以及逐维系数 `affine_layers.f32` 等。请求含 `image`、`prompt`、`profile`、`max_new_tokens`、`warmup`、`repeats`。复核已有结论只需第 1 节命令。

## 3. 硬件模块与验证进度

| 研究内容 | 工程入口 | 验证范围 |
|---|---|---|
| 处理器端部署 | [早期部署](../deployment/README.md) | 处理器端（PS，ARM）环境、启动与基础推理实验。与可编程逻辑（PL）加速分开看。 |
| 跨进程解码接续 | [KV 接口](../fpga_accel/kv_handoff/KV_INTERFACE_CN.md)、[协议](../fpga_accel/kv_handoff/protocol.py)、[结果](../fpga_accel/kv_handoff/REPORT_CN.md) | KV 是注意力保存的键和值。NX 独立进程恢复后可继续生成；还没有证明 FPGA 可完整接替解码。 |
| 六通道解码矩阵核 | [六通道 HLS](../fpga_accel/q8q8_gemv_stream6_hls/)、[系统集成](../fpga_accel/q8q8_stream6_system/build_system.tcl)、[实现报告](../fpga_accel/q8q8_stream6_system/REPORT_CN.md) | 六通道矩阵核和最小 PS 系统通过 200 MHz 布局布线。六通道是并行计算和访存路径，不是六份独立 DDR 带宽。 |
| 权重读取与压缩 | [DDR 探针](../fpga_accel/ddr_read_probe/)、[双缓冲](../fpga_accel/sparse_q8_research/buffering.py)、[2:4 压缩](../fpga_accel/sparse_q8_research/sparse24.py)、[结果](../fpga_accel/sparse_q8_research/BUFFER_AND_PRUNING_FOLLOWUP_CN.md) | 双缓冲让传输和计算重叠，剪枝减少传输量。仿真周期、内存带宽假设和实测时间需分别看。 |
| 视觉编码器划分 | [代价复核](2026-11-28-NX_FPGA_COST_REVIEW_CN.md)、[稠密矩阵核](../fpga_accel/fpga_autonomous/phase2_dense/)、[注意力接口](../fpga_accel/fpga_autonomous/phase3_mass_integration_r6/INTERFACE_R2_CN.md) | 保留 RTL（电路描述）、测试与综合脚本。[验收记录](../fpga_accel/fpga_autonomous/closeout_20261207_r1/README.md) 说明哪些输入由仿真回放、哪些仍待接入。 |
| 前馈网络分片 | [研究报告第 5、6 节](../reports/nx_fpga_technical_report_20261215/组会汇报.md) | 分别按词元或中间通道拆分。需要比较两条并行支路中较慢的一条，再加无法重叠的准备与合并时间。工程见 [第 15 层前馈网络分片](../fpga_accel/fpga_autonomous/layer15_ffn_shard/README.md)。 |

硬件目录保留代表性设计版本，不含所有过渡版本、生成的 IP、存储初始化数据、仿真波形或工程缓存。HLS 是将 C/C++ 转成硬件描述的高层综合；Tcl 用于在对应版本的 Vivado/Vitis 中建工程、综合与布局布线。真实工程需要匹配的工具、器件支持、许可和测试向量。缺少这些条件时先读报告，不能把局部仿真当作板端结果。

### 3.1 主机端验证

[测试入口](../scripts/prototype_tests.mk) 使用 GNU Make 和支持 C++17 的编译器。第一条命令核对 KV 缓存的连续与跨步布局，以及注意力概率计算。第二条命令需要 llama.cpp 源码，第三条命令需要 Vitis HLS 头文件和 GMP。后两条命令中的路径变量指向本机安装目录。

```bash
make -f scripts/prototype_tests.mk check
make -f scripts/prototype_tests.mk greedy LLAMA_SRC="$LLAMA_SRC"
make -f scripts/prototype_tests.mk unpack HLS_INCLUDE="$XILINX_HLS/include"
```

[原始解包](../fpga_accel/sparse_q8_research/native.cpp)与[连续解包](../fpga_accel/sparse_q8_research/stream.cpp)是两份独立的综合输入，均定义同名矩阵核。`unpack` 用合成字节流逐项校验两种实现，再比较输出记录。完整矩阵的 C/RTL 协同仿真另需实验输入向量。

### 3.2 注意力缓存电路

[概率累加单元](../fpga_accel/system_redesign/probability_state_cost.cpp) 由 Vitis HLS 生成 Verilog，再与 [R6 缓存控制电路](../fpga_accel/fpga_autonomous/phase3_mass_integration_r6/src/) 一起编译。下面的命令适用于已加载 Vitis HLS 与 Vivado 2023.2 的终端。每次综合使用新目录。

```bash
root="$PWD"
rtl="$root/fpga_accel/fpga_autonomous/phase3_mass_integration_r6"
mkdir -p build
work=$(mktemp -d "$root/build/mass.XXXXXX")
cd "$work"
vitis_hls -f "$root/fpga_accel/system_redesign/build_probability_mass.tcl"
cp "$rtl/tests/exp_rom.mem" .
xvlog -sv -i "$rtl/src/vendor_r1" -i "$rtl/src" fixed_probability_mass_lane_project/solution/syn/verilog/*.v "$rtl"/src/vendor_r1/*.sv "$rtl"/src/*.sv
xelab work.native_mass_cache_r1 -mt 2 -s mass_top
cd "$root"
```

`mass_top` 是顶层展开后生成的仿真快照。以上流程核对模块和端口连接；完整回放仍需原始激励和参考输出。稠密矩阵核的 [V3 权重布局](../fpga_accel/fpga_autonomous/phase2_dense/src/weight_layout_v3.py) 和 [权重复用接口生成程序](../fpga_accel/fpga_autonomous/phase2_dense/scripts/install_reuse_rtl.py) 属于另一套工程，后者依赖已准备的 HLS 仿真工程。

### 3.3 本机硬件研究归档

[第 15 层前馈网络分片](../fpga_accel/fpga_autonomous/layer15_ffn_shard/README.md) 收录按行切分的 NX 计时、按通道切分的两端代码、Vivado 2018.3 电路和图 9 至图 13 的可追溯数据。主机测试可直接运行 `python3 -B fpga_accel/fpga_autonomous/layer15_ffn_shard/verify_host.py`。真实 RTL 回放、NX CUDA 编译和 ZCU102 路由的外部依赖分列在工程说明中。

[视觉注意力硬件对照](../fpga_accel/fpga_autonomous/attention_2018_3/README.md) 收录稠密共享阵列、并行与串行算术、操作数银行和常驻 K/V 的代表版本。Vivado 2018.3 的归档保留原始工具报告；3.2 节另为 Vitis/Vivado 2023.2 的基础工程。第 15 层 177.8 MHz 的结果属于布局布线，联合回放的毫秒数使用 NX 单板实测和假定链路参数。双板端到端结果尚待测量。

## 4. 视觉词元选择与对照实验

[评测代码](../evaluation/README.md) 和 [选择器历史实验](../selector_research_runs/) 记录了缩图、均匀取样、按问题打分和渐进式选组的比较。目录名采用“日期-实验名称”。本次归档精选了[问题适配器的计算过程](../selector_research_runs/2026-10-23-query-adapter-gate/mechanism.py)、单轮训练结果和阶段选组代码。脚本可能依赖此前未发布的特征、数据划分或中间产物。

- [早期选择器硬件](../fpga_accel/token_selector_hls/)：尝试用规则的空间位置和固定数量的视觉组，稳定硬件输入大小。
- [问题引导的单轮训练](../selector_research_runs/2026-10-25-query-single-epoch/REPORT_CN.md)：冻结主模型，只训练视觉适配器。同一适配器在 243 道开发题上按问题选组答对 170 题，均匀选组答对 172 题。因此没有把这版学习型选择器作为最终默认。
- [后续选组规则](../selector_research_runs/2026-11-02-stage-rule-diagnostic/selection.py) 与 [阶段模型](../selector_research_runs/2026-11-02-stage-rule-diagnostic/stage_model.py)：供检查何时裁剪、哪些图像信息丢失。开发集实验不能与首页的最终测试分数合并。
- [解码方案对比](../fpga_accel/real_decode_validation/RECOVLM_COMPARISON_CN.md) 和 [创新性复核](MAIN_INNOVATION_SCREEN_20261207_CN.md)：记录改用其他平台或模型后，哪些带宽与算法结论不能直接照搬。

新实验先固定输入、对照方式和计时边界。比较双板时须计入数据准备、传输、等待、合并与两块板的能量，不用最终测试答案选择参数。
