# NX与ZCU102的KV交接边界

## 本轮已经验证什么

最新已完成独立语言进程接续：原NX图文进程保存的KV，在仅加载同一Q8语言模型的新进程中恢复，不读图片/视觉模型、无Prefill。1预热+3正式，每次4步共16步的151936维F32 logits与原连续解码逐字节相同，CPU重新核argmax和位置。证据在`artifacts/isolated_r1/analysis_r1`。这关闭了该单图短序列对原进程残留状态的依赖问题，尚未证明跨运行时或FPGA等价。

有效KV导出已改用已有GGML二维API，36900小请求合并为72次调用，只搬16367616字节；同轮原生/二维导出1223.158/64.515ms且字节一致。独立进程恢复160.925ms是NX GPU软件对照，未来ZCU102接收不需要这次GPU恢复。下面原生导出1.36秒等为首次记录，不能当最新接口耗时。

传输工具支持按大小上限、模型身份、请求ID、长度和SHA256检查合成载荷。NX现有USB网络上的合成传输已完成；真实图像Prefill KV也已另行导出并解析，但真实KV传输及ZCU接收未打通，不是端到端异构模型推理。

## 从源码确认的约束

锁定源为llama.cpp提交178a6c44937154dc4c4eff0d166f4a044c4fceba。`include/llama.h`提供`llama_state_seq_get_data`；公开接口先写uint32魔数0xaf143cd8、int32源序列ID，再由内部`state_seq_write_data`写memory模块。初版解析器遗漏公开接口这8字节，在真实文件检查时失败，记录保留于`native_export_r1/parsed/FAILURE.json`；修正版`parsed_r2`已通过。`llama_state_seq_save_file`还有额外文件封装，不能整体当成原始KV。

`src/llama-kv-cache.cpp`的`state_write`先保存stream数、cell数、位置和序列元数据，再保存V是否转置、层数、逐层K和V的类型/尺寸/数据。全部K先写，再写V。原生状态不是单个无头F16数组，物理缓存容量与实际有效Token数也不同。

`src/llama-kv-cells.h`保存base pos及x/y；`llama-hparams.cpp`中M-RoPE的`n_pos_per_embd()`为4。下一Token的四路位置和mtmd生成位置delta必须另行导出，不得简单用“输入Token数”替代。`models/qwen3vl.cpp`中K先做QK Norm和RoPE再送Attention，导出已缓存K后不能重复施加RoPE。

## 当前软件草案

`native_kv.py`只接受冻结源、flags=0主机可读字节、单stream/单序列、F16、36层8头128维全Attention缓存。测试可缩小几何，但不称其他模型通用支持；遇到类型/布局/尺寸不匹配立即拒绝，不静默重解释或重新量化。

草案交换布局为`[K然后V][layer][token][kv_head][head_dim]`，F16小端。转置V变回Token行主序，保留所有half位模式和base/x/y元数据。该布局是可验证的软件中间格式，不是最终PL存储布局；Attention计算核和DMA适配后再冻结物理布局。

CPU夹具覆盖cell-major/转置V、M-RoPE位置、截断、尾部垃圾、错误类型、层数、F16位模式及公开API封装错误。实际NX Q8图像Prefill共4次：111个有效Token，36层、8个KV头、每头128维，原生文件16370724字节，规范KV载荷16367616字节；V确实按通道主序保存。四份规范KV的SHA完全相同。实际图为352×256、88视觉Token，原生帮助函数返回下一时间位置34，不能拿111替代它。

稳态三次Prefill均值1351.970ms，原生导出1355.457ms。后一项包含状态大小计算、分配、公开API GPU→主机导出和同步，不含写文件、网络或规范格式重排。它不是物理链路极限：转置V按每层1024个通道逐次调用tensor导出，可能产生大量小拷贝，但尚未做事件级归因，不宣布唯一原因。应优先设计按层批量导出/重排并验证数值，不能直接把目前接口当低开销交接。

本工具的单用户模板产生23文字+88视觉=111Token，旧HTTP基线是22文字+88视觉=110Token；只用于接口验证，不把两个不同输入计时直接当性能提升或退化。

## 必须一并交接的状态

- 模型、tokenizer、运行时和RoPE配置的版本身份。
- 各层有效K/V、Token顺序和单序列位置元数据。
- Prefill结束时的下一Token四路位置及mtmd位置delta。
- 明确首个答案Token由谁采样：推荐先由NX产生首Token，再交给FPGA计算后续Token；还需携带首Token ID、EOS/停止规则和实际有效上下文长度。
- 权重两端预先驻留，不把每步4GB权重通过网线发送；PS接收完毕、校验并完成DMA可见性后才启动PL。

仍需验证缓存布局、KV读取Attention、Norm/MLP/RoPE/Softmax、词表头与采样的完整Decode。现有六通道GEMV只是矩阵计算核，不能单独承担全部Decoder逻辑。
