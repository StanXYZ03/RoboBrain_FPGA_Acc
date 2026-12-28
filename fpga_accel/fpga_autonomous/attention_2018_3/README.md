# 视觉矩阵与注意力硬件归档

该工程保存 RoboBrain2.5-4B 视觉编码阶段的 Vivado 2018.3 原型。注意力先做 Q×K 得到分数，再计算 Softmax；概率与 V 相乘后，跨片累加并输出。用于静态投影的稠密矩阵与注意力共享部分乘加电路。各版本保留原有 K32 策略及数值规则。

| 数据或阶段 | 数据格式与几何 |
|---|---|
| 共享矩阵阵列 | 定点乘加按 32 元素组供数。QK 生成 W40 有符号定点分数；静态矩阵输出 FP32。身份随请求和分片传播。 |
| 本地概率计算 | 以 N96 分片为基本输入，输出 P8 概率码及 U16 跨片尺度，保留首片及跨片状态。完整 K352 测试跨多个片，每头 36 个查询。 |
| PV 与融合 | 概率和 V 向量进入共享阵列，末级尺度和累加输出 FP32。常驻方案只在新对象装填时写 K/V，靠对象和代次确保读取正确。 |

| 工程 | 内容与验证范围 |
|---|---|
| [稠密共享阵列](dense_shared/) · [测试清单](dense_shared/native/unit.prj) | 稠密矩阵与权重复用、32 元素组供数及静态矩阵回放。 |
| [融合算术](shared_arithmetic/) · [完整注意力仿真清单](shared_arithmetic/connected/attention/unit.prj) | 共享乘法、移位与舍入的局部 A/B、连接后的 QK、Softmax、概率缓存、P-scale、PV 与最终输出。 |
| [静态串行对照](serial_arithmetic/) | 串行共享减少算术资源，但静态矩阵实测仿真从 1,006 增至 1,735 拍。记录了暂停与恢复测试及隔离布线。 |
| [操作数银行](operand_banking/) | R18 主要源树、近邻版本差异、测试和物理报告，保留布局时序不足的对照。 |
| [两套实测源码快照](connected_snapshots/) · [后续模块](overlays/) · [常驻 K/V 记录](reports/RESIDENT_KV_SYSTEM_PROGRESS_R1_CN.md) | 双通路尺度、并行 P-scale、W40 导出快照和常驻 K/V 的对照依据。分支覆盖及缺失夹具见各项目报告和 [来源清单](PROVENANCE.json)。 |
| [早期稀疏边界审查](reports/sparse_offload_boundaries_r1/RESULT_CN.md) · [仓库原有稀疏工程](../../sparse_q8_research/) | 双缓冲、2:4 权重压缩方案及为何当时的板间预算约束了这些方案。 |

## 构建与复核

目标为 ZCU102 的 XCZU9EG，使用 Vivado 2018.3。同目录下的 `unit.prj` 是该实验的源码清单。源码放入独立构建目录，按清单恢复对应浮点 IP 的仿真产品与 Vivado 自带 `glbl.v`，并将数学查找表和该实验夹具放到仿真目录。例如静态阵列使用如下命令。

~~~bash
xelab xil_defaultlib.tb_fullwidth_shared_array_r1 xil_defaultlib.glbl -prj unit.prj \
  -L unisims_ver -L floating_point_v7_1_7 -L xpm -mt 2 -s dense_shared_tb
xsim dense_shared_tb -runall
~~~

[共享算术综合 Tcl](shared_arithmetic/physical/b/synth.tcl) 与 [布局布线 Tcl](shared_arithmetic/physical/b/route.tcl) 从该目录的独立工作副本依次运行 `vivado -mode batch -source synth.tcl` 和 `vivado -mode batch -source route.tcl`。该隔离构建的输入 RTL 见同目录的配置与 [原生算术](shared_arithmetic/native/)，浮点配置由同目录的 `*_ip.tcl` 提供。串行对照沿用 [本身的构建脚本](serial_arithmetic/physical/)。自有 HLS 生成的 Verilog 随源树归档以固定版本，厂商生成的 IP、布线网表、实际激活与权重夹具需按各验证合同恢复。数学指数表随完整注意力清单归档。R18 和后续改动应各自核对分片和身份接口，避免混编不同基线。

常驻 K/V 和并行 P-scale 的连接快照由以下命令恢复。每份清单记录外部回放夹具的哈希，复用相同源码时仍按同一快照的哈希校验。

~~~bash
python3 -B fpga_accel/fpga_autonomous/attention_2018_3/prepare_connected.py \
  resident_kv_head18_r1 build/resident_kv
~~~

工作目录的 `unit.prj` 指定连接测试台 `xil_defaultlib.tb_live_shared_attention_r1`。另一已归档的快照名为 `parallel_pscale_connected18_r1`。

静态矩阵 FP32 的 [HLS 源码、测试和构建脚本](dense_shared/hls_2018_3/) 单独归档。复制到空目录后用 Vivado HLS 2018.3 运行 `vivado_hls -f build.tcl`，依次进行 C++ 仿真和高层综合。同目录的综合报告来自随后生成原生 RTL 的 `sf18_6`，来源见哈希清单。

## 证据与边界

- 双通道共享局部算术的历史布局布线使用 2,206 LUT、2,085 FF 和 6 DSP，5 ns 内部建立及保持余量为 +1.658/+0.011 ns。原生整头 K128 仿真两臂均为 10,743 拍，并逐位核对 2,048 个 FP32 包。独立对照的布线后网表曾有 3 个差异。 [算术复核](reports/FPGA_ARITHMETIC_REVIEW_20261210_CN.md)
- K352 常驻 K/V 的历史 RTL 回放中，36 查询从 109,022 拍的 R19 基线降为 58,977 拍，相同输入的仅常驻 K 版本为 84,318 拍。该结果覆盖整头局部供数和计算。 [常驻实验](runs/resident_kv_head18_r1/RESULT.json)
- 视觉局部对照中的资源和内部时序、局部 RTL 周期、采用带宽假设的成本预算分别保存。完整视觉栈布线、板间通信时延及 NX+ZCU102 端到端结果仍待实测。 [R18 物理结果](operand_banking/reports/) · [P-scale 连接记录](runs/parallel_pscale_connected18_r1/RESULT.json)

归档复核在新目录重新装配两份连接快照，每份均通过 Vivado 2018.3 RTL 源码编译。静态矩阵的 Vivado HLS C++ 仿真核对 4,096 条记录并完成高层综合。原始布线数据见各自的历史报告。
