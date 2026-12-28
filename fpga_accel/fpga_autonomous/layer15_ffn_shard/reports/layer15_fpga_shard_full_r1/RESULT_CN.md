# 第 15 层 256 通道 FPGA 分片

## 真实权重和完整投影

原 4B Q8 的第 15 层中间维度为 9,728。本版 FPGA 计算通道 `[9472, 9728)`，每行从 80 个归一化后的 Q8 激活组起步，依次经过 gate/up、SwiGLU、G32 重量化和 down，到 2,560 个 FP32 部分和。NX 对应计算前 9,472 通道。系统验证沿用 K32、原模型及原选中行顺序。

本机 Vivado 2018.3 的完整 64 路 RTL 仿真跑通两条真实第 15 层输入。复位并重载后重跑第一条，共 7,680 个 down 值与相同二进制浮点累加顺序的参考逐位一致。两个夹具相对双精度指数参考的最大 L2 相对误差为 4.75115e-7。该误差覆盖 FPGA 分片，整层合并还需要与 NX 原输出核对。实测 RTL 拍数从核接收请求后，到最后一块交付为 20,614 和 20,639，含测试反压。原生 CUDA D4 字节仍需要单独采集。 [原始计算核结果](../../runs/layer15_full_shard_l64_r1/RESULT.json)

独立 C++ 复算两份捕获的全部 140 行及 358,400 个分片 down 值，最坏单行 L2 相对误差为 7.54681e-7。相对双精度指数参考，35,840 个中间 Q8 码全部一致，1,120 组中的 1,080 组尺度不同。两条 RTL 夹具的误差与独立复算一致。 [第一个输入](../../runs/layer15_shard_numeric_all_rows_r1/vsr-zs-train-2930.csv) · [第二个输入](../../runs/layer15_shard_numeric_all_rows_r1/vsr-zs-train-3344.csv)

2,088,960 字节原 Q8 权重按 64 路分块装入片上银行。协议仿真逐字核对完整冷载入、两条请求和 5,120 个返回值，覆盖 5 项错误、标签绕回和 64 拍背压。该轮以参考数据核对协议接收和输出，计算时序使用完整真实核的独立仿真。首次协议运行失败源于 Windows Vivado 启动器拆分通用参数，第二次改用编译定义后通过。 [完整帧核对](../../runs/layer15_full_shard_axis_abi_r2/RESULT.json) · 首次启动日志（原档未收录）

第一版实际组合综合已完成单元映射，在转换网表并导出完整资源及时序前触及原定 1,800 秒上限。原始日志保留生成 FP IP 的多驱动警告，后续以完整网表的结构 DRC 核实。新版将输入缓存改成同步预读并固定权重写地址，先对相同输入复验，再重新综合。 首次综合日志（原档未收录） · 退出记录（原档未收录）

同步 RAM 版再次核对全部 7,680 个输出，在相同暂停下保持各行拍数。新版真实核的两行热启动批量测试核对了 5,120 个输出，完整批量首部到末流拍实测 42,814 个 RTL 周期，含 14 拍输出暂停。该轮由测试台先写满真实权重银行，冷装载流由完整协议测试逐字核对。 [新版完整计算核](../../runs/layer15_full_shard_l64_ram_r1/RESULT.json) · [真实计算核批量测试](../../runs/layer15_full_shard_batch_axis_seed_ram_r1/RESULT.json)

## DMA 和 NX 接续

| 项目 | 字节数 |
| --- | ---: |
| 一次冷装载，含首部 | 2,088,976 |
| 每精算行请求 | 2,896 |
| 每精算行完整返回 | 10,264 |
| 批量首部 | 8 |

批量 RTL 允许 1–96 行在一次双向 DMA 提交中完成。96 行用于覆盖已有 68–72 行的全部原生输入。批量传输保留逐行标签和状态，出现中间行故障时提前结束响应，并排空未处理请求。最大批次和故障复验通过，共验 256,000 个输出数据字、4 项故障和 700 拍背压。该批量协议测试使用参考算子回包，另行运行真实计算核的批量仿真。 [批量协议结果](../../runs/layer15_full_shard_batch_axis_abi_ram_r1/RESULT.json)

请求首部由魔数、操作、行标签和 32 位载荷数构成。响应包含首部、结果和状态／周期尾部。NX 按实际 DMA 接收长度、标签和状态验证整批数据，再合并 FP32 部分和。C++ 参照程序用两条真实输入的序列核对 D4 重排、5,120 个合并数值，以及后续行失败时的整批拒绝。合并对端为合成夹具。DMA 寄存器测试覆盖实际长度、收先于发、40 位地址和错误后停止接受事务，使用模拟设备。 [参考夹具与身份](../../runs/layer15_shard_host_wire_r3/RESULT.json) · C++ 测试输出（原档未收录） · [AXI DMA 直接模式](https://docs.amd.com/r/en-US/pg021_axi_dma/Direct-Register-Mode-Simple-DMA)

ZCU102 第一版工程通过 PS、AXI DMA、DDR 地址映射和流式分片检查。DMA 寄存器窗口 `0xA0000000`，长度寄存器 23 位。板端用户态双向 DMA 探针已用同代 SDK 交叉编译为 AArch64 Linux ELF。它依赖板载驱动发布专用寄存器和预留非缓存 DMA 缓冲，实际映射待板上确认。 [ZCU102 设计检查](../../runs/layer15_full_shard_axis_bd_r1/RESULT.json) · [实时输入帧](../../runs/layer15_shard_host_wire_r4/RESULT.json) · [UIO 映射接口](https://kernel.org/doc/html/v4.15/driver-api/uio-howto.html)

继续检查生成的 Verilog 时发现，PS 直接请求 200 MHz 实际生成 187.481262 MHz。新版工程保留板卡约 100 MHz 的 PS 基准，并由 PL 时钟管理模块产生约 200 MHz。第一次全局综合在技术映射阶段连续低于内存保护阈值，已停止该自有进程并保留记录。接续分别综合计算核和 PS/DMA 外壳，再合并完整网表做资源和时序检查。 [首次整板退出记录](../../runs/layer15_full_shard_axis_board_impl_r1/implement.json) · [Vivado 2018.3 分层网表流程](https://docs.amd.com/api/khub/documents/dUZkF9u9qQ4x4MtRgpH9aQ/content#page=19)

同步 RAM 计算核完成综合并导出网表，共 82,877 LUT、158,960 个寄存器、572 个 BRAM36 等效和 248 个 DSP。5 ns 估算 setup −1.283 ns、hold +0.033 ns。结构检查通过多驱动和组合环，最差 setup 路径从 SwiGLU 查表 RAM 到 FP32 概率打包寄存器。新版把乘积、插值求和和 FP32 打包分拍，2,048 个真实通道逐位一致，单个值增加 2 拍。真实四路投影测试把浮点贡献的计算移出累加反馈，保持 G32 累加顺序，100 个 FP32 结果逐位一致，gate/up 1,615→1,221 拍，down 175→141 拍。整核和布线按新版单独核对。 [综合报告](../../runs/layer15_full_shard_axis_map_r2/RESULT.json) · 最差路径（原档未收录） · [SwiGLU 回归](../../runs/layer15_shard_swiglu_pipeline_r1/RESULT.json) · [投影配对](../../runs/layer15_shard_feedback_pair_r2/RESULT.json)

改版 64 路整核通过相同真实输入和复位重跑，7,680 个 FP32 值逐位一致，首行末输出从 20,614 降至 16,166 拍。真实计算核经两行批量 DMA 协议，5,120 个值逐位一致，首部到末输出 42,814→33,918 拍，减少 20.8%。ZCU102 工程以普通 Verilog 顶层接入 PS/DMA 与计算核，绕开 Vivado 2018.3 模块引用的 Tcl 加载问题。新的端口宽度、复位极性和地址均已核对，PS 基准为 99.990005 MHz，生成计算时钟为 199.980010 MHz。新版计算核单独映射后，与整板外壳合并布线。 [修订整核](../../runs/layer15_full_shard_l64_ram_overlap_r1/RESULT.json) · [真实批量帧](../../runs/layer15_full_shard_batch_axis_seed_ram_overlap_r1/RESULT.json) · [修订板级连线](../../runs/layer15_full_shard_axis_bd_r4/RESULT.json)

改版计算核映射占 81,757 LUT、160,058 个寄存器、572 个 BRAM36 等效和 248 个 DSP。5 ns 综合估算 setup/hold +0.050/+0.033 ns，结构检查通过。最差路径转到 G32 量化的扫描选择。另备扫描预读方案，704 个组的尺度和 22,528 个 Q8 码逐位一致，每组保持 59 拍。首次新版外壳综合因安装目录的 Tcl 读文件失败，已保留原始日志并用工作区同版副本重试。 [改版计算核映射](../../runs/layer15_full_shard_axis_map_r3/RESULT.json) · [量化预读](../../runs/layer15_shard_quant_prefetch_r1/RESULT.json) · 外壳首次日志（原档未收录） · [PS 生成文件和时钟分频](../../runs/layer15_zcu102_ps_platform_r1/RESULT.json)

PS/DMA 映射与计算核已合并，结构报告无多驱动及组合环。整板映射共 90,787 LUT、173,062 个寄存器、577 个 BRAM36 等效和 248 个 DSP。整板布局物理优化后的 setup 估算为 +0.007 ns。第一轮布线触及 7,200 秒进程上限，冲突节点降至 683，关闭的布局检查点已保存，改用另一个布线策略从该检查点接续。 [整板映射复核](../../runs/layer15_zcu102_physical_review_r2/RESULT.json) · 第一轮实现日志（原档未收录） · [布线指令说明](https://docs.amd.com/api/khub/documents/1L9RR_SaSyaOlegqnaskpw/content#page=89)

第二轮从同一布局检查点用 `AlternateCLBRouting` 接续。首次全局迭代冲突降到 0，随后报告中间 setup/hold 为 −2.030/−0.026 ns。时序驱动重布在冲突降到 117 时触及 5,400 秒上限。该轮只保留原布局与运行日志，尚未产出布线检查点或可上板映像。接续用窄装载器减少权重写入扇出，再检查综合资源和布线时序。 第二轮原始日志（原档未收录） · [退出证据](../../runs/layer15_full_shard_axis_board_impl_r6/implement.json) · [独立复核](../../runs/layer15_zcu102_physical_review_r3/RESULT.json)

窄总线冷装载候选用 544 位缓冲分对写入原权重银行，替换两处 17,408 位权重暂存阵列。组件遍历真实的 2,088,960 字节权重，核对全部 245,760 对银行写入，含中途复位和流暂停，装载共 768,273 拍。真实四路投影经新装载器写入后仍有 100 个 FP32 结果逐位一致，gate/up 与 down 拍数保持 1,221 和 141。 [完整权重流核对](../../runs/layer15_shard_serial_cold_load_r1/RESULT.json) · [接入投影验证](../../runs/layer15_shard_serial_projection_r1/RESULT.json)

窄装载器经 32 位流接口接入真实 64 路整核。完整冷装载接受 522,240 个权重字，从帧首到应答末尾共 768,011 拍。随后两行真实输入产生的 5,120 个 FP32 值全部逐位一致，首部到末输出保持 33,918 拍，含 14 拍输出暂停。该回归还拒绝一个错误外层帧。新版已转入同频率、同综合选项的网表资源核对。 [完整冷装载和计算结果](../../runs/layer15_full_shard_batch_axis_ram_overlap_serial_load_r1/RESULT.json) · 原始仿真日志（原档未收录）

窄装载计算核在与宽装载版相同的 5 ns 时钟、Vivado 2018.3 及保留层级综合选项下，LUT 从 81,757 降到 77,220，寄存器从 160,058 降到 125,729，保留 572 BRAM36 等效和 248 DSP。组合结构检查通过，综合时序估算仍为 setup/hold +0.050/+0.033 ns，主要 setup 路径在 G32 量化扫描。接入同一 PS/DMA 外壳后，整板映射为 86,250 LUT、138,733 FF、577 BRAM36 等效和 248 DSP。板级时钟、32 位 DMA 与复位检查通过。整板布局及布线前优化后，setup 估算余量为 +0.014 ns，已保存布局检查点并开始正式布线。 [新计算核映射](../../runs/layer15_full_shard_axis_map_r4/RESULT.json) · [同条件宽装载核](../../runs/layer15_full_shard_axis_map_r3/RESULT.json) · [ZCU102 连接检查](../../runs/layer15_full_shard_axis_bd_r5/RESULT.json) · [整板映射与布局](../../runs/layer15_full_shard_axis_board_impl_r7/PLACEMENT_REVIEW.json)

窄装载版的 217,265 条可布线网络全部完成布线，路由错误为 0。布线后占 82,329 LUT、135,868 FF、577 BRAM36 等效和 248 DSP。最终 setup/hold/脉宽余量为 −1.088/+0.010/+0.998 ns，时钟覆盖检查清零。最差 setup 路径从 G32 已捕获输入经过同拍多级最大值比较到 Q8 输出的清零控制，逻辑延迟 1.754 ns，走线延迟 3.972 ns。200 MHz 版保留已布线检查点，暂缺合格 bitstream。 [独立物理复核](../../runs/layer15_zcu102_physical_review_r4/RESULT.json) · 最差 setup 路径（原档未收录） · 时钟覆盖（原档未收录）

针对最差路径，单独分拍组内比较和跨组最大值更新，将空组与非法组的清零从比较链末端移到下一拍。704 个 FP32 尺度与 22,528 个 Q8 码逐位一致，正常组延时由 59 增至 61 拍。接续在完整数据流中核对该修改。本机同步验证实际修改 MMCM 输出分频的降频运行档，保留原版的布线和时序结果。 [G32 分拍仿真](../../runs/layer15_shard_quant_scan_pipeline_r1/RESULT.json) · [Vivado 2018.3 属性修改说明](https://docs.amd.com/api/khub/documents/1L9RR_SaSyaOlegqnaskpw/content#page=143)

同器件、同 5 ns 时钟的单个 G32 量化器，用真实浮点 IP 独立布局布线。分拍前后 setup 余量为 +0.046 和 +1.203 ns，hold 为 +0.013 和 +0.011 ns，两臂内部网络全部布线。LUT 从 2,135 降至 2,079，寄存器从 2,389 增至 2,613，DSP 保持 1 个。该结果用于复核最差路径修改，200 MHz 整板仍需同样独立计时。 隔离综合（原档未收录） · 隔离布线（原档未收录）

G32 分拍版通过了真实 64 路整核回归。完整冷装载仍接收 522,240 个权重字、耗时 768,011 拍。两行的 5,120 个 FP32 输出逐位一致，热批次从 33,918 变为 33,922 拍，含同样的 14 拍输出暂停。整核综合占 76,894 LUT、127,537 FF、572 BRAM36 等效和 248 DSP，5 ns setup/hold 估算 +1.303/+0.033 ns。整板进入增量实现，输入哈希核对表明与基准相比仅替换 G32 模块。 [整核仿真结果](../../runs/layer15_full_shard_batch_axis_ram_overlap_serial_load_pipelined_scan_r1/RESULT.json) · [整核综合](../../runs/layer15_full_shard_axis_map_r5/RESULT.json) · [增量实现输入](../../runs/layer15_full_shard_axis_board_impl_r8/START.json) · [Vivado 2018.3 增量实现说明](https://docs.amd.com/api/khub/documents/1L9RR_SaSyaOlegqnaskpw/content#page=105)

G32 分拍版整板的 217,911 条可布线网络全部接通，占 82,036 LUT、137,461 FF、577 BRAM36 等效和 248 DSP。200 MHz setup/hold/脉宽余量为 −0.823/0.000/+0.998 ns，setup 仍有 15,763 个失败端点。原 G32 比较链修复后，最差路径移至投影的 `receive_second` 到 `saved_dot` 写使能，走线 4.683 ns，占数据路径的 84.3%。这一轮高复用 Default 增量路由继承参考的 −1.088 ns 目标，Vivado 2018.3 的 Explore 模式允许以 0 ns 为目标做独立后续对照。 [路由结果](../../runs/layer15_full_shard_axis_board_impl_r8/board_route_status.rpt) · [整板时序](../../runs/layer15_full_shard_axis_board_impl_r8/board_timing_summary.rpt) · [最差 setup 路径](../../runs/layer15_full_shard_axis_board_impl_r8/board_setup.rpt) · [AMD 文档](https://docs.amd.com/api/khub/documents/1L9RR_SaSyaOlegqnaskpw/content#page=99)

分拍版的约 168.4 MHz 运行档将 MMCM 硬件输出分频设为 7.125，Vivado 推导计算时钟周期 5.938 ns。217,911 条网络全部保留，setup/hold/脉宽余量为 +0.113/0.000/+1.467 ns，失败端点和时钟覆盖异常均为 0。hold 余量按报表精度为 0.000 ns。已生成并复核 26,510,903 字节的 ZCU102 bitstream。生成过程报告 0 个 DRC 错误、160 个警告、6 个建议，未出现旧版的 `PDRC-153` 警告。160 MHz 档保留用于对照。 [168.4 MHz 时序](../../runs/layer15_zcu102_clock_divider_eco_r2/RESULT.json) · bitstream（原档未收录） · 文件头和哈希（原档未收录） · 生成日志（原档未收录）

标称 160 MHz 运行档保持原 PS 时钟及 MMCM 反馈倍频，只把物理 `CLKOUT0_DIVIDE_F` 从 6 改为 7.5。Vivado 从已写入的 MMCM 参数重新推导出 6.250 ns 的计算和 DMA 时钟，217,265 条可布线网络全部保留，setup/hold/脉宽余量为 +0.160/+0.010/+1.623 ns，时钟覆盖检查清零。生成的 ZCU102 bitstream 为 26,510,903 字节，文件头型号 `xczu9eg-ffvb1156-2-e`，SHA-256 已复核。Vivado 生成位流时报告 0 个 DRC 错误，另保留 162 个警告和 7 个建议用于板上验收，其中包括一条自动插入 BUFG 的警告。本机未识别到可连接的 ZCU102 或 NX 调试接口，实板和整机测量待执行。 [160 MHz 时序复核](../../runs/layer15_zcu102_clock_divider_eco_r1/RESULT.json) · bitstream（原档未收录） · 文件头与哈希（原档未收录） · DRC 报告（原档未收录） · 设备检查（原档未收录）

同一 bitstream 对应的布线检查点逐叶核对了 `PDRC-153` 所指 BUFG 的输出。1,056 个负载都是 FDRE 的 `CE` 引脚，实际寄存器时钟仍由经过静态时序检查的 MMCM 时钟驱动。 BUFG 负载原表（原档未收录） · 归类结果（原档未收录）

从三个板级工程导出的 Vivado 元数据逐项核对了同一份 PS 初始化。GEM3 已启用，PS 基准为 99.990005 MHz，DMA 控制窗为 `0xA0000000–0xA0000FFF`，收发均通过 HP0 低 DDR，AXI 流为 32 位、内存接口为 128 位、地址为 40 位。板端 Linux 的设备树和内核驱动仍需与实际启动镜像核对。 [硬件接口复核](../../runs/layer15_zcu102_platform_review_r1/RESULT.json) · [复核源码](../../ports/layer15_fpga_shard_full_r1/review_board_platform.py)

链路支持原整批传输和有序分块传输。分块允许前一段回传、当段 DMA 和下一段接收并行，批内保留完整标签。PC 夹具实际验证两方向重叠、标签绕回、晚到错包导致整批失败。两份 AArch64 程序均已编译。48 行分成六段时，请求 139,096 字节、响应 492,696 字节，均含应用层首部。千兆线路单向理想时间分别为 1.113 和 3.942 ms，属于链路筛查值。 链路夹具和程序指纹（原档未收录）

无损回传候选保留 FP32 原样回退。独立 RTL 验证 5,248 个浮点位模式，覆盖输出暂停和复位取消。追加的帧级验证保留原行身份及状态，真实两行的完整响应从 20,528 字节降到 18,288 字节，减少 10.91%。本机 C++ 解码逐位复原 5,120 个真实值及 2,560 个含回退测试值，拒绝四种错包。当前板级候选仍使用原始 FP32 回包。 打包 RTL（原档未收录） · 帧级 RTL（原档未收录） · C++ 解码结果（原档未收录）

两份真实激活复算得到的 140 行、358,400 个 FP32 部分和，按当前 64 值打包规则计算，含全部对齐和帧头后从 1,436,960 字节降至 1,280,704 字节，减少 10.87%。5,600 块中有 17 块使用原样回退。128 值备选在同一数据上估算再减少约 0.74 个百分点。该备选的较大缓冲和物理时序未验证。 复算命令（原档未收录） · 字节核对（原档未收录）

后续无损候选在发送上一块时接收下一块，复用原打包器的独立输入副本。6,941 个输出字、行身份及帧边界逐字一致。连续流的局部时间由 15,190 降到 8,042 拍，输入输出周期性暂停时由 16,918 降到 8,880 拍。测试覆盖输出被暂停时复位、完整块之后的截短帧以及原样回退。接收端 C++ 例程直接解码到合并所需的 FP32 缓冲，复原 5,120 个真实值和 2,560 个含回退测试值，七种坏帧均被拒绝。该候选尚未接入真板数据路径。 连续流对照（原档未收录） · [暂停对照](../../runs/layer15_lossless_reply_overlap_r2/RESULT.json) · 接收端解码结果（原档未收录）

原生 CUDA 探针链接冻结 NX 构建的量化符号，仅采集字节。公开 ggml 的 Q8_0 D4 说明用于核对候选格式，实际输入以冻结构建的采集为准。已有工具可读入两条真实 D4 并据此重新生成逐位检查。 [NX 字节采集源](../../ports/layer15_fpga_shard_full_r1/capture_cuda_d4.cpp) · [ggml D4 定义](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/mmq.cuh)

第 15 层双板配对重放源码接入原有五份夹具与固定 MMQ 路径，使用同一原始残差和回填行。候选侧计入 GPU 原生 D4 生成、NX 前 9,472 通道、物理链路、回传完整性校验、合并与 GPU 写回。合并在 GPU 进行，省去 NX 部分和回到 CPU 的路径。包含预留缓冲映射的板端驱动已写入接续工程。重放和驱动仍待目标工具链编译与板上验收。 接续接口（原档未收录） · 配对重放源码（原档未收录） · [GGML 量化接口参照](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/quantize.cu)

本机 AArch64 编译器发现重放程序的 `sync()` 同时匹配 CUDA 同步封装和 Linux 同名函数。R2 显式指向 CUDA 同步封装后通过语法检查。五个 ggml 公共头文件均与原 NX 实测版本的 SHA-256 一致。CUDA 运行时与原调度策略使用声明桩，目标 NX 的 CUDA 链接与 GPU 执行待验证。新增构建入口保留冻结配方的编译器、包装符号及库顺序，已核对生成命令。重放在计时前以首、中、尾三行的原生 CUDA 单行量化验证整批块顺序，并保存实际量化字节。 首次编译错误（原档未收录） · [修正版语法检查](../../runs/layer15_fpga_shard_hybrid_syntax_r4/RESULT.json) · [NX 头文件与符号](../../runs/layer15_fpga_shard_hybrid_syntax_r2/FROZEN_API.json) · [R2 接续说明](../../ports/layer15_fpga_shard_hybrid_r2/README_CN.md)

## 同条件净收益测量

保持真实输入、原回填行、GPU 调度、精度和输出接收边界。先做单层同输入交替配对，整机再以相同图像和问题跑单板与异构短答。分别记录冷启动的 GGUF 读入、板载写入和首请求，以及常驻后从激活准备到可用合并输出的墙钟。常驻测试包含 GPU 量化和复制、物理传输、实际 FPGA 权重银行读取、回传校验、合并和写回。端到端比较以整机墙钟和输出核对为准。单板旧测量保留为参考，配对测试同轮重测。 [原单板实测范围](../layer15_visual_split_r1/RESULT_CN.md)

五份原始输入的固定 MMQ 基线中位耗时为 5.994–6.479 ms。按实际原始帧大小、两行整核 RTL 拍数和理想千兆全双工线速外推，160 MHz 整帧方式的 FPGA 支路为 8.451–10.141 ms，按行流水为 4.345–5.193 ms。模型把跨块收、算、发尽可能重叠，未计网络协议、线程调度、DMA 软件、GPU 准备及合并开销。实际异构总耗时还取决于并行的 NX 支路。首次双板测试应分别保留 1、2、4、8 行分块与整帧的链路原始计时，选定分块后再测五份夹具和整机请求。 [排程计算源码](../../ports/layer15_fpga_shard_full_r1/review_transport_window.py) · [五份输入计算表](../../runs/layer15_shard_transport_window_r1/RESULT.json)

板端分块程序将收发线程的生命周期延长到整批。48 行逐行分块时，收发任务仍按原顺序交付，板端新建线程数由 95 降至 2。三轮本机回归分别通过 12 个旧版逐字对照和 4 条失败路径，覆盖 40、48、96 行、末块不足、标签绕回及读写失败。新版已用 SDK 2018.3 交叉构建为 AArch64 Linux ELF，实际板端线程及 DMA 开销待测。 [新版源码](../../ports/layer15_fpga_shard_transport_r2/shard_board_pipeline.hpp) · [本机测试](../../runs/layer15_shard_transport_workers_r3/test.log) · 板端程序（原档未收录）

从两例原始捕获按原入选顺序生成了 40、48 行的实际传输夹具。请求由冻结 FP32 激活重建 G32，参考回包使用逐行 CPU 结果。其中两条已在 RTL 仿真覆盖的输入和 FP32 输出均逐位复核通过。本机验证器可逐字核对 225,280 个参考输出，保存实际返回周期，并拒绝末行数据错误、标签错误和全零周期。用原 `nx_fpga_link_measure.elf` 收集板端回复后，可用 `prepare_link_replay.py <夹具目录> --verify <case_id> <实际回包>` 核对。 [夹具与来源](../../runs/layer15_link_capture_geometry_r1/RESULT.json) · [本机验证器测试](../../runs/layer15_link_capture_geometry_r1/LOCAL_VERIFIER_TEST.json)

本机 USB 设备及有线邻居记录未找到可验证的 ZCU102 和 NX 端点。两份位流的物理编程次数、双板配对次数及整机净收益实测次数均为 0。接通两板后先核对 UIO、实际 D4、回包及周期，再按相同请求比较两种推理的整机墙钟。 本机设备检查（原档未收录） · 上次可达时的板端核对（原档未收录）
