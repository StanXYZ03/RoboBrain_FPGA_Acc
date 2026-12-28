# 第 15 层投影核尺度结果暂存

## 改动与当前验证

原 200 MHz 整板最差 setup 路径从投影加法的 `receive_second` 到尺度单元 `saved_dot` 的写使能，10 级逻辑，走线 4.683 ns。加入一条尺度结果暂存槽后，尺度单元的接收许可由寄存的槽状态决定。加法器仍按原顺序消费 FP32 块，首次结果启动增加一拍，之后各权重块的计算可以提前。出错时排空已启动但尚未提交的结果。 [原最差路径](../../runs/layer15_full_shard_axis_board_impl_r8/board_setup.rpt) · [新版 RTL](../../ports/layer15_fpga_shard_full_r7/tiled_q8_projection.sv)

四路使用同一份真实 Q8 权重及原测试台。含复位后重跑，共核对 100 个 FP32 值逐位一致。80 组 gate/up 时延由 1,221 变为 1,222 拍，8 组 down 由 141 变为 142 拍。原用例含 58 拍回包暂停、非法投影或尺度以及复位后的身份恢复。 [实测仿真](../../runs/layer15_shard_delta_slot_projection_r1/RESULT.json)

四路 5 ns 综合对照中，`saved_dot` 的 42 个写使能端点保留。原投影退休相位寄存器出现在基线的使能逻辑起点，新版该依赖为 0。小核资源从 2,928 LUT、4,169 FF 变为 2,947 LUT、4,300 FF，BRAM36 等效和 DSP 分别为 32 和 14。综合估算 setup 余量为 +2.112 和 +2.254 ns。 [综合对照与原始网表查询](../../runs/layer15_delta_slot_isolated_map_r1/RESULT.json)

同器件、同 5 ns 约束的四路布局布线对照已经完成。setup 余量由 +0.905 ns 提高至 +1.287 ns，hold 均为 +0.010 ns。基线 7,312 条、新版 7,479 条内部网络全部布线。布线后 LUT 为 2,817 和 2,834，FF 为 4,149 和 4,280，BRAM36 等效和 DSP 分别为 32 和 14。该四路核沿用实际浮点 IP，其报告覆盖内部时序。 [四路布局布线对照](../../runs/layer15_delta_slot_isolated_route_r1/RESULT.json)

64 路真实 DMA 冷装载及两行热批次已通过。全部 522,240 个真实权重字用时 768,011 拍，与基线一致。5,120 个 FP32 输出逐位一致，原测试的 14 拍暂停及一个错误外层包均覆盖。两行热批次由 33,922 增至 34,018 拍，增加 0.28%。 [整核回归结果](../../runs/layer15_shard_delta_slot_batch_r1/RESULT.json) · [回归固定输入](../../runs/layer15_shard_delta_slot_batch_r1/START.json)

完整 64 路 5 ns 综合占 78,128 LUT、129,622 FF、572 BRAM36 等效、248 DSP。相对同选项的原计算核增加 1,234 LUT 和 2,085 FF。672 个 `saved_dot` 写使能端点未发现从投影退休相位寄存器出发的路径。综合估算 setup/hold 为 +1.213/+0.033 ns，结构检查为零违规。 [完整综合](../../runs/layer15_full_shard_axis_map_r6/RESULT.json) · [结构检查](../../runs/layer15_full_shard_axis_map_r6/mapped_structural_drc.rpt)

整板增量 Explore 布局在剩余物理内存持续低于保护阈值时退出，保留了合并映射检查点。随后从该检查点完成 Default 增量布局，布局阶段 setup 估算为 −0.567 ns。单线程 Explore 布线以 0 ns 为目标完成。 [第一次实现与资源保护记录](../../runs/layer15_full_shard_axis_board_impl_r9/implement.json) · [恢复布局记录](../../runs/layer15_full_shard_axis_board_impl_r10/RESULT.json) · [布线续跑输入](../../runs/layer15_full_shard_axis_board_impl_r11/START.json)

新整板的 219,831 条可布线网络全部接通，布线错误与时钟覆盖异常均为 0。布线后占 84,155 LUT、139,546 FF、577 BRAM36 等效、248 DSP。200 MHz 的 setup/hold/脉宽余量为 −0.504/0.000/+0.998 ns，setup 违例端点有 7,462 个。上一版 200 MHz 的 setup 余量为 −0.823 ns，违例端点为 15,763 个。两次整板实现的 RTL 和布线策略均有变化，RTL 单独的布线对照见四路实验。 [整板独立复核](../../runs/layer15_zcu102_physical_review_r7/RESULT.json) · [整板时序原表](../../runs/layer15_full_shard_axis_board_impl_r11/board_timing_summary.rpt)

200 MHz 下的最差路径现为同步复位寄存器到第 39 个权重银行的 BRAM 使能，逻辑 0.151 ns、走线 4.729 ns。该网表将下一条时序瓶颈定位到了板级控制分发。 [最差路径原表](../../runs/layer15_full_shard_axis_board_impl_r11/board_setup.rpt)

## 177.8 MHz 位流与实测边界

实际 MMCM 输出分频设为 6.75，Vivado 推导出 5.625 ns 的计算时钟。setup/hold/脉宽余量为 +0.120/0.000/+1.310 ns，失败端点和时钟覆盖异常均为 0，全部 219,831 条网络保留。位流为 26,510,903 字节，器件、文件头和 SHA-256 已校验。生成过程有 0 个 DRC 错误、160 个警告和 6 个建议。 [177.8 MHz 时序](../../runs/layer15_zcu102_clock_divider_eco_r3/RESULT.json) · 位流（原档未收录） · [文件头与哈希](../../runs/layer15_zcu102_clock_divider_eco_bit_r3/BITSTREAM_HEADER_REVIEW.json)

用各自版的真实 RTL 拍数和通过时序的周期换算，同样的两行 FPGA 热批次由 201.429 微秒降至 191.351 微秒，计算和片上流接口的换算耗时减少 5.00%。两板尚未接通，板卡编程、双板配对和整机净加速实测次数均为 0。可用 168.4 MHz 和 160 MHz 位流做物理对照。 [历史位流与物理接续](../layer15_fpga_shard_full_r1/FPGA_HANDOFF_RESULT.json)

配对计时审计新增两条支路的实测预算。用 NX 前缀、串行准备和合并等实测项，计算把 FPGA 支路设为零耗时后仍有多少收益空间。如果空间为零或负值，优先减少 NX 留存工作或串行开销。如果 FPGA 支路最长且有收益空间，进一步压缩实际权重访问、流传输和握手。已用 95 对模拟计时和两个明确瓶颈用例核对计算。 [配对预算工具](../../ports/layer15_fpga_shard_hybrid_r3/review_branch_budget.py) · [本机审计测试](../../runs/layer15_branch_budget_audit_test_r1/RESULT.json)
