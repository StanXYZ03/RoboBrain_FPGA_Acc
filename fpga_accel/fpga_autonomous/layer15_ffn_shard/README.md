# 第 15 层前馈网络分片

## 范围与接口

该工程比较 RoboBrain2.5-4B Q8 预填充第 15 层的两种切分。按词元切分改变 NX 上执行完整前馈计算的行数，检验 GPU 是否切换矩阵规格。按中间通道切分保留相同输入行，让 NX 处理 9,472 通道、ZCU102 处理尾部 256 通道，再将两个 2,560 维结果逐项相加。

| 数据 | 形状与格式 |
|---|---|
| 单行输入 | 2,560 个激活，按 80 组 × 32 个有符号 INT8 值打包，每组带一个 FP32 尺度。含帧头共 2,896 B。 |
| Gate 和 Up | 各取原 [2,560, 9,728] 矩阵的最后 256 列。Gate 投影后执行 SiLU，与 Up 结果逐项相乘，然后重新量化。 |
| Down | 取原 [9,728, 2,560] 矩阵的最后 256 行，将分片结果投影回 2,560 维。三套 Q8 权重合计 2,088,960 B。 |
| 单行输出 | 2,560 个 FP32 值，带身份、状态和服务周期，共 10,264 B。帧按小端编码，错误身份或不完整结果整批丢弃。 |

| 入口 | 用途 |
|---|---|
| [按行调度](ports/layer15_visual_split_r1/ffn_split.cpp) · [采样与计时](ports/layer15_visual_split_cupti_r1/) | 在相同 NX 输入中减少完整计算的视觉行并观察 GPU 规格。 |
| [计算核](hardware/rtl/full_ffn_shard.sv) · [投影](hardware/rtl/tiled_q8_projection.sv) · [激活与重定标](hardware/rtl/shard_swiglu.sv) · [权重供数](hardware/rtl/q8_weight_pair_loader.sv) | 保存 177.8 MHz 结果所用的 64 路 RTL、共享乘加、两级比较、片上权重和前置寄存。 |
| [板级顶层](hardware/rtl/layer15_zcu102_top.v) · [AXI 批接口](hardware/rtl/shard_dma_batch_axis.sv) · [PS/DMA 建图](ports/layer15_fpga_shard_full_r1/create_zcu102_bd.tcl) | 还原 ZCU102 PS、DDR、时钟、控制与数据搬运的连接。 |
| [帧协议](ports/layer15_fpga_shard_full_r1/shard_wire.hpp) · [板端收发程序](ports/layer15_fpga_shard_full_r1/zcu102_shard_exchange.cpp) · [NX 链路计时](ports/layer15_fpga_shard_full_r1/nx_fpga_link_measure.cpp) | 打包、验包、DMA、网络收发与归并。另保留 [分批流水](ports/layer15_fpga_shard_transport_r2/) 和 [直接接收及联合回放](ports/layer15_cosim_r1/)。 |
| [按通道对照](ports/layer15_fpga_shard_hybrid_r3/) · [分段写入与复算](reports/layer15_projection_delta_slot_r1/RESULT_CN.md) | 收录 NX 端候选、流水退役测试及失败的 200 MHz 对照。历史启动和取数程序按本机路径、进程控制和复用的中间产物编写，归档为报告和可迁移的入口。 |

## 主机、仿真与物理实现

以下命令从仓库根目录执行，使用 Python 3.10 及以上版本和支持 C++17 的编译器。第一项测试使用合成帧，覆盖 40、48、96 行、标签绕回和末段错误。第二项读取归档中的 NX 原始计时与 RTL 记录，生成带输入哈希的时延复算结果。输出路径须为新文件。

~~~bash
p=fpga_accel/fpga_autonomous/layer15_ffn_shard
python3 -B "$p/verify_host.py"
python3 -B "$p/ports/layer15_cosim_r1/review_layer_cosim.py" \
  runs/layer15_cosim_warm_chunks_r1/RESULT.json build/layer15_cosim.json --nx-baseline gate_up_separate
~~~

硬件使用 Vivado 2018.3、XCZU9EG-FFVB1156-2-E 和 ZCU102 3.2 板定义。浮点 IP 的 Tcl 配置见 [ip](hardware/ip/)。源文件复制到新的构建目录，所有下列 Vivado 命令均在该目录运行。第三步接合计算和 PS 分区，产生 200 MHz 路由结果。第四步沿用物理设计修改时钟的流程，计算端时钟周期为 5.625 ns。原增量布局检查点留在实验档案中，重新运行的物理结果须重新验收。

~~~bash
python3 -B "$p/hardware/prepare_build.py" build/layer15 --board
cd build/layer15
vivado -mode batch -source synth_core.tcl
vivado -mode batch -source synth_shell.tcl
vivado -mode batch -source assemble_zcu102_partitions.tcl
cp board_routed.dcp original_board_routed.dcp
vivado -mode batch -source clock_177mhz.tcl
~~~

原版真实回放使用 [测试台与编译清单](benches/)。[夹具生成器](hardware/prepare_warm_fixture.py) 按原 SHA256 核对冷装载帧、真实激活与参考输出，再生成权重银行和回放帧。原始夹具路径由持有者通过参数提供。生成的厂商仿真文件也由同版 Vivado 恢复，以下命令在一个新准备的构建目录中运行。通过 IP 构建产生的三个 VHDL 包装文件由脚本复制到构建目录，与编译清单的名称一致。

~~~bash
vivado -mode batch -source generate_simulation.tcl
cp benches/tb_warm_chunks.sv benches/warm_chunks.prj .
python3 -B "$fixture_tool" . --cold-rtl "$cold_run" --wire "$wire_run" --captures "$capture_run"
xelab xil_defaultlib.tb_warm_chunks xil_defaultlib.glbl -prj warm_chunks.prj \
  -L unisims_ver -L floating_point_v7_1_7 -L xpm -mt 2 -s warm_chunks_tb
xsim warm_chunks_tb -runall
~~~

`fixture_tool` 为仓库内 `hardware/prepare_warm_fixture.py` 的完整路径，其余三个变量指向合法持有的实验目录。NX 测量程序使用 [归档的 MMQ 路由头文件](ports/include/)，还需与原试验匹配的 llama.cpp/ggml（含 CUDA 路由接入）、CUDA、CUPTI 和 JSON 头文件。模型权重、真实权重银行、原始数据、D4 激活、整批回包、运行库、许可证、生成 IP、布局检查点和编程文件由各实验环境另行保存。板端运行仍需 Linux DMA 映射、匹配的系统配置和硬件。

## 结果与图表出处

| 证据 | 对照与结论 |
|---|---|
| NX 局部实测 | 由 48 行规格降至 40 行时，中位数节省 0.476～0.502 ms。按通道分片的缩减后 GPU 用时仍需独立测量。 [按行分片报告](reports/layer15_visual_split_r1/RESULT_CN.md) |
| 历史 RTL 仿真 | 真实 15 行产生 38,400 个匹配 FP32 值。1、2、4、8 行小批分别用 17,010、34,018、68,034、136,066 拍。 [回放记录](runs/layer15_cosim_warm_chunks_r1/RESULT.json) |
| 历史布局布线 | 200 MHz 最差建立余量 −0.504 ns。177.8 MHz 的建立、保持余量为 +0.120、0.000 ns，使用 84,155 LUT、139,546 FF、577 个 BRAM36 等效单元和 248 DSP。 [200 MHz 记录](runs/layer15_full_shard_axis_board_impl_r11/RESULT.json) · [177.8 MHz 时序](runs/layer15_zcu102_clock_divider_eco_r3/board_timing_summary.rpt) · [资源](runs/layer15_zcu102_clock_divider_eco_r3/board_routed_utilization.rpt) |
| 双板条件估算 | 900 Mb/s、30 GB/s、每批两行且少复制一次时，40/48 行两例预计慢 37.3/54.7 μs。FPGA 实板输出、合并后的整层误差、双板端到端净收益和能耗尚待测量。 [联合回放报告](reports/layer15_cosim_r1/RESULT_CN.md) |

| 组会图 | 原始记录和计算依据 |
|---|---|
| 图 9 · 行数与 GPU 规格 | [强制 MMQ 逐次计时](reports/layer15_visual_split_r1/nx_evidence/forced_mmq/runs.csv) · [NX 切分源码](ports/layer15_visual_split_r1/ffn_split.cpp) · [汇总](reports/layer15_visual_split_r1/RESULT.json) |
| 图 10 · 通道划分 | [权重切片](ports/layer15_fpga_shard_full_r1/split_layer15_q8.py) · [分片 RTL](hardware/rtl/full_ffn_shard.sv) · [接口常量](ports/layer15_fpga_shard_full_r1/shard_wire.py) |
| 图 11 · 板间搬运和调度 | [板端程序](ports/layer15_fpga_shard_full_r1/zcu102_shard_exchange.cpp) · [切批和流水](ports/layer15_fpga_shard_full_r1/shard_link_pipeline.hpp) · [主机端传输结果](runs/layer15_shard_transport_workers_r3/RESULT.json) |
| 图 12、图 13 · 分批时间、带宽和临界条件 | [315 条 NX 原始计时](reports/layer15_gate_up_fusion_r1/nx_evidence/forced_mmq/runs.csv) · [逐批 RTL 周期](runs/layer15_cosim_warm_chunks_r1/RESULT.json) · [回放程序](ports/layer15_cosim_r1/review_layer_cosim.py) · [315 次归档结果](reports/layer15_cosim_r1/STRONG_BASELINE.json) · [95 次归档结果](reports/layer15_cosim_r1/RESULT.json) · [原绘图程序](../../../reports/nx_fpga_technical_report_20261215/src/figures.py) |

[来源与哈希](PROVENANCE.json) 记录随附的原始资料、归档整理以及本机专用脚本的取舍。

归档复核通过 C++ 收发与错误处理测试、Vivado 2018.3 源码编译和真实测试台展开。用原实验输入重建的 66 份回放夹具与留存文件逐字节一致。95 次和 315 次两套离线复算分别与原报告的各场景结果一致。177.8 MHz 的时序与资源数字沿用原布局布线报告。
