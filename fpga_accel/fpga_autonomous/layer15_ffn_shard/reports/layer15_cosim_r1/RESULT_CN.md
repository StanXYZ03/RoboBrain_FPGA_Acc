# 第 15 层 FPGA＋NX 净时延仿真

**当前 256 通道切法尚未通过稳健净加速门槛。** 分片算术、接收端数据与身份已单独核对。完整第 15 层排程只有在乐观假设下出现小幅净收益，降低有效带宽后收益翻负。整机仍缺同输入的混合输出对照和请求墙钟。

## 比较边界

- 连同第 15 层归一化、原行选择、FFN、写回和散回，共使用 5 例冻结的 NX `forced_mmq` 原始输入，精算行数为 40 或 48。主对照用较快的独立复测中未融合的现有投影，每例 63 次正式时延，共 315 次。NX 单板各例中位数为 5.987–6.458 ms。原始 95 次时延也重放，结论一致。原 4B Q8、K32 和选择顺序保持一致。 [较强 NX 原始记录](../layer15_gate_up_fusion_r1/nx_evidence/forced_mmq/runs.csv) · [原 95 次记录](../layer15_visual_split_r1/nx_evidence/forced_mmq/runs.csv)
- FPGA 处理 `[9472,9728)`，NX 前缀处理其余 9,472 通道。FPGA 2,088,960 字节 Q8 权重预装片上银行，热仿真包含银行读取、三次投影、中间量化和 AXIS 批量收发。冷装载独立实测 768,011 拍，按已通过时序的 177.778 MHz 换算为 4.320 ms，板端读取权重文件、握手及初始化另计。 [冷装载原始结果](../../runs/layer15_shard_delta_slot_batch_r1/RESULT.json) · [时钟报告](../../runs/layer15_zcu102_clock_divider_eco_r3/RESULT.json)
- 用现有板端程序的一次 DMA、一个预读和一个在途回包来排程。每行 2,896 字节请求、10,264 字节回复，计入流帧头和以太网分帧、板端内存复制、DMA 设置、标签验证、NX 额外 D4 量化、激活和部分和复制、FP32 合并及写回。原 NX 实测已经包含的公共算子只计一次。 [排程和字节账](../../ports/layer15_cosim_r1/review_layer_cosim.py)
- 实机缺 9,472 通道前缀的同输入时延。扣除共同阶段后令 GPU 随通道数同比缩短，或用已有 J48→J40 行几何实验估计更小收益，均为敏感性设定。1 Gb/s 和 51.2 GB/s 采用 NX 官方峰值做乐观场景。中间情景设 900 Mb/s、NX 有效 30 GB/s、板端复制 2 GB/s 和每块 DMA 20 µs，并计入 40 µs 额外串行固定开销。乐观场景对应 4 GB/s、8 µs、25 µs。TCP ACK、系统调度抖动及分配器时延缺少设备标定。 [NVIDIA 官方规格](https://developer.nvidia.com/blog/introducing-jetson-xavier-nx-the-worlds-smallest-ai-supercomputer/)

## RTL 分块与整层回放

四种分块共使用 15 条从真实捕获激活重建的输入行，38,400 个 FPGA FP32 部分和逐位一致，含标签绕回。下表的 RTL 时间按 177.778 MHz 换算，包含 AXIS 收发。FPGA 支路时间是降低有效带宽场景下、直接回收 FP32 时的完整支路估计。 [RTL 原始日志](../../runs/layer15_cosim_warm_chunks_r1/xsim_console.log) · [RTL 机器结果](../../runs/layer15_cosim_warm_chunks_r1/RESULT.json)

| 每块行数 | RTL 周期 | RTL 时间 | 40 行 FPGA 支路 | 48 行 FPGA 支路 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 17,010 | 95.681 µs | 5.078 ms | 6.068 ms |
| 2 | 34,018 | 191.351 µs | 4.802 ms | 5.712 ms |
| 4 | 68,034 | 382.691 µs | 4.850 ms | 5.720 ms |
| 8 | 136,066 | 765.371 µs | 5.247 ms | 6.097 ms |

直接收集 FP32 回包的接收端在本机重放真实 40、48 行数据，20 个正常批次逐字一致，8 个末段错误均整批拒绝。此版本在 FPGA 分支运行期间完成数据拼接，省去会合后的载荷读取和写入。NX CUDA 程序尚未接入该可移植实现。 [回包回归](../../runs/layer15_cosim_payload_r2/RESULT.json)

下表为 5 例第 15 层采用两行分块时的中位数范围，正值表示 FPGA＋NX 更快。两行分块在测试场景中均有最短的 FPGA 支路。 [315 次复测回放](STRONG_BASELINE.json) · [95 次原始回放](RESULT.json)

| 仿真假设 | 现有接收端 | 直接回收 FP32 | 直接回收正收益 |
| --- | ---: | ---: | ---: |
| 线速、NX 峰值带宽、GPU 按通道缩短 | +16.6 至 +25.7 µs | +35.8 至 +41.7 µs | 315/315 |
| 降低有效带宽、GPU 按通道缩短 | −88.1 至 −64.6 µs | −55.4 至 −37.3 µs | 0/315 |
| 降低有效带宽、GPU 按行几何敏感部分估计 | −174.5 至 −152.1 µs | −141.7 至 −124.8 µs | 0/315 |

在两行直接回收的乐观场景，全体重放最小收益为 30.3 µs。再加 50 µs 串行成本后，315 次均无收益。降低有效带宽时，两行和四行的 FPGA 支路始终能被估计的 NX 前缀覆盖，一行和八行则会在部分情况下拖长关键路径。正收益需要 NX 省去超过 188.1 µs（40 行）或 217.7 µs（48 行），才能覆盖直接回收后的串行额外成本。按通道模型只省约 151–163 µs。保持同样的 NX 假设，即使把 FPGA 支路耗时设为零，315 次也全部无净收益。若 NX 已热、首个异构请求须同场装载 FPGA 权重，即使沿用乐观假设，预计增加约 2.98–3.39 ms，且尚欠文件读取、握手和初始化。

整帧模式先读完整请求、后发送完整回复。即使按 1 Gb/s、无协议开销和内部逐行服务下界，FPGA 支路仍至少需要 7.875 ms（40 行）或 9.449 ms（48 行），已经超过相同输入的 NX 层级中位耗时。按现有两行流水，下一项能改变结论的证据是匹配的 9,472 通道前缀计时，或在按通道模型下可复核地把转换与合并串行成本再压低约 37–56 µs。完整混合结果与 NX 单板的相对 L2 误差仍须通过原配对工具的 `2e-5` 门槛。 [双板数值检查](../../ports/layer15_fpga_shard_hybrid_r2/paired_layer15.cpp)

## 复现

```powershell
python -B fpga_local/ports/layer15_cosim_r1/run_warm_chunks.py --attempt 1
python -B fpga_local/ports/layer15_cosim_r1/run_payload_check.py --attempt 2
python -B fpga_local/ports/layer15_cosim_r1/review_layer_cosim.py runs/layer15_cosim_warm_chunks_r1/RESULT.json fpga_local/reports/layer15_cosim_r1/STRONG_BASELINE.json --nx-baseline gate_up_separate
python -B fpga_local/ports/layer15_cosim_r1/review_layer_cosim.py runs/layer15_cosim_warm_chunks_r1/RESULT.json fpga_local/reports/layer15_cosim_r1/RESULT.json --nx-baseline visual_split
```
