# 第 15 层双板重放 R2

R2 显式调用 `native_ffn::sync()`，避免引入 Linux 网络接口头后和 `unistd.h` 的 `sync()` 发生名称冲突。第 15 层通道划分、回填行、浮点合并及计时边界沿用 R1 接续说明（原档未收录）。

NX 端以 `build_nx.py` 读取原版 `NX_COMPILE_COMMAND.json` 和 `VERIFIED_SHA256.json`，保留原工具链、CUDA 包装符号和链接顺序。该脚本在新目录生成编译记录、输入哈希和可执行文件。Windows 的 `--plan-only` 模式生成命令和源码指纹供复核，实际链接需要目标 NX 的原库和头文件。双板运行前需核对原模型和五份夹具的固定哈希。 冻结编译命令（原档未收录） · 冻结输入指纹（原档未收录）

```sh
python3 build_nx.py NX_COMPILE_COMMAND.json VERIFIED_SHA256.json NEW_BUILD_DIR
```

配对重放的各阶段边界及板端命令见 R1。使用 `NEW_BUILD_DIR/paired_layer15` 运行 R2。每例正式计时前抽取首、中、尾三行，以同一 CUDA 符号单行调用对照整批 D4 的 144 字节分块顺序，核对后保存整批原生 D4。目标机链接、CUDA D4 采样和物理计时分别留存结果。

R2 的 `review_pairs.py` 计算各段中位数和 NX 与 FPGA 两支路的重叠窗口。它逐次检查准备、并行运行、合并与写回的时间能否落在当次墙钟时间内，保留没有归入单段的耗时。
