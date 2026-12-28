# RoboBrain2.5-4B 的边缘推理与 FPGA 加速实验

一张图片和一句话交给模型，例如“杯子在盘子左边吗？”，从打开图片到模型答完，需要多久、消耗多少能量？如果把一部分计算交给 FPGA，省下的时间够不够抵消数据传输和结果合并？这个仓库记录了我们在 **Jetson Xavier NX 和 Xilinx ZCU102** 上对这两个问题的研究。

**目前可以复核的加速来自 NX 单板。** 在固定的真假短答任务上，不裁剪图像信息的优化方案把平均耗时从 **1,559 ms 降到 984 ms（1.58 倍）**。FPGA 部分有矩阵核、注意力电路、仿真和时序分析，尚未测得两块板一起运行比优化后的 NX 更快。333 ms 的目标仍未达到。

- 想了解整个课题：读 [图文研究报告（13 幅图）](reports/nx_fpga_technical_report_20261215/组会汇报.md)，再看 [PCIe 与千兆以太网的补充核算](fpga_accel/system_redesign/artifacts/pcie_gen2_review_r1/REPORT_CN.md)。
- 想检查数字：按下方命令离线复算，查看 [实测汇总](fpga_accel/system_redesign/artifacts/final_eval_score_r1/RESULT_CN.md) 和 [逐次计时表](fpga_accel/system_redesign/artifacts/final_eval_score_r1/timing_energy.csv)。
- 想接手开发：从 [工程导航](docs/ENGINEERING_GUIDE_CN.md) 找到各模块入口、依赖及验证范围。

本分支是研究成果精选。根目录的 `CURRENT_STATUS.md` 和 `TODO.md` 保留早期实验记录，最新结果以本页链接的报告和数据为准。

## 模型怎样处理一张图片

![从图片到答案的三个阶段，以及讨论过的 FPGA 分工位置](reports/nx_fpga_technical_report_20261215/figures/fig01_overview.png)

1. **视觉编码**：把图像分成小块，通过 24 层视觉网络，再把相邻图块的特征合成语言模型能读取的视觉词元（Token）。
2. **预填充（Prefill）**：36 层语言网络一次处理图像信息和问题，建立上下文，给出第一个答案词元的分数。
3. **解码（Decode）**：利用之前保存的上下文逐步生成后续词元，直到输出结束标记。

视觉网络和语言网络的每一层都有前馈网络（FFN），负责变换每个位置的特征。报告里拆分的 9,728 个通道属于**语言模型预填充时某一层的 FFN**，并非视觉编码与预填充之间另加的阶段。

## NX 实测结果

使用 [RoboBrain2.5-4B](https://huggingface.co/BAAI/RoboBrain2.5-4B) 的 Q8 版本。VSR 是图像空间关系判断任务：模型读图，判断一条描述是真是假。正确率来自预先筛选的 **686 张图、1,182 题**，不代表完整官方测试集。性能另取其中 64 张固定图片，每种方法每图预热 1 次、正式测 3 次。

| 方法 | 答对题数 | 正确率 | 平均耗时 | 95% 请求在此时间内完成 | 每次回答的模块能耗 |
|---|---:|---:|---:|---:|---:|
| 原生 Q8 | 902 | 76.31% | 1,559.5 ms | 1,574.3 ms | 23.15 J |
| **不裁剪，优化执行流程（默认）** | **905** | **76.57%** | **984.3 ms** | **1,003.5 ms** | **14.55 J** |
| 均匀保留 32 组，完整计算语言 FFN | 783 | 66.24% | 729.7 ms | 739.0 ms | 9.50 J |
| 保留 32 组，部分层近似计算 | 784 | 66.33% | 686.8 ms | 727.8 ms | 8.90 J |
| 保留 32 组，扩大近似范围 | 688 | 58.21% | 673.5 ms | 729.8 ms | 8.66 J |

默认方案复用相同输入模板的开头，把同一请求的图像和后续文字一起送入语言模型，使用半精度视觉 FFN 权重副本，并按矩阵尺寸选择 GPU 计算程序。**多答对 3 题不足以说明准确率提高**。如果在第 6 个视觉层后只保留 32 组（K32），短答还能更快，但正确率下降约 10 个百分点。这里用的是均匀选组，早期训练的打分器没有用于最终方案。

计时从打开图片到答案自然结束，不含模型装载和公共初始化。能量由 NX 模块的 VDD_IN 输入功率积分估算，不含整机或 FPGA。长文本需要更多次解码，不能套用上面的短答耗时。

## 在自己的电脑上核对结果

在仓库根目录使用 Python 3.10 或更新版本。下面两条命令只读本地文件，不需要模型、测试集、GPU 或开发板。

```bash
python3 -B scripts/check_published_results.py
python3 -B fpga_accel/system_redesign/pcie_gen2_review.py
```

第一条复算 **960 条**正式记录的均值、中位数、95 分位数和能耗，并按公布的答对题数核算百分比。它不读取标准答案，也不重新推理。第二条用记录中的字节数和带宽假设核对 **20 条**传输预算，不能代替 PCIe 实测。

## FPGA 放在哪里才有收益

| 尝试 | 怎样验证 | 得到的结论 |
|---|---|---|
| [把整个解码交给 FPGA](fpga_accel/system_redesign/artifacts/buffer_pruning_goal_r1/REPORT_CN.md) | 双缓冲、2:4 剪枝、稀疏矩阵核仿真和 DDR 读取量核算 | 即使主要矩阵每 4 个权重只留 2 个，每步仍需读 2.64 GB。按 14.928 GB/s 假设，仅读取约需 177 ms，已超过 NX 历史单例的 121 ms/步。 |
| [让 FPGA 处理视觉网络](fpga_accel/fpga_autonomous/closeout_20261207_r1/README.md) | 矩阵核与注意力电路验证，比较逐层回传和整段回传 | 整段回传能减少通信次数。部分电路已验证；完整数据供给、全核时序及双板实测仍缺。 |
| [拆分预填充中的 FFN](reports/nx_fpga_technical_report_20261215/组会汇报.md) | 以第 15 层为例，NX 和 FPGA 分担 9,472 和 256 个中间通道 | 48 个词元的算例中，预计少算 163 微秒，准备及合并等开销约 218 微秒，单层反而慢约 55 微秒。这是估算。 |

## 仓库包括什么

| 目录 | 内容 |
|---|---|
| [evaluation](evaluation/) · [configs](configs/) | 任务评测、实验配置和对照方法。 |
| [deployment](deployment/) | 早期 ZCU102 的 ARM 端启动、模型移植和板端验证。 |
| [selector_research_runs](selector_research_runs/) | 视觉词元打分、选择、训练与诊断的历史尝试，按实验日期组织。 |
| [fpga_accel/system_redesign](fpga_accel/system_redesign/) | NX 推理实现、计时和能耗统计、计算与通信预算。 |
| [fpga_accel/kv_handoff](fpga_accel/kv_handoff/) · [sparse_q8_research](fpga_accel/sparse_q8_research/) | 模型上下文交接、双缓冲与稀疏权重实验。 |
| [fpga_accel/fpga_autonomous](fpga_accel/fpga_autonomous/) · [q8q8_stream6_system](fpga_accel/q8q8_stream6_system/) | 代表性硬件源码、仿真测试、接口和实现记录。 |
| [docs](docs/) · [reports](reports/) | 研究设计、结果、插图和各阶段局限。 |

这里发布的是研究源码和精选实验记录，包含早期选择器的实现与对照。RoboBrain 主模型权重、原始数据集、最终测试逐题答案、私有编译库、Vivado 工程缓存和烧录文件不随仓库分发。报告第 15 层分片的完整电脑端硬件工程未在此服务器找到，当前仅收录其分析和图表。重跑硬件或模型前请先看[环境与文件说明](docs/ENGINEERING_GUIDE_CN.md)。
