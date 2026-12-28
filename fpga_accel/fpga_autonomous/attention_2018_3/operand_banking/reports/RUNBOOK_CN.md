# 本机操作数访存复验

所有命令从 `$ARCHIVE/` 运行。原 Vivado 2018.3、器件 `xczu9eg-ffvb1156-2-e`、独占本任务 CAD 锁、监控内存和超时的策略见 工作区规则（原档未收录）。已封存运行号只用于读取。复跑单个原生夹具时分配新运行号。

## 已运行的主要命令

实际批处理程序由各次运行的 `START.json` 和命令回执记录。成功或失败的原始日志与结果分别留在 `runs` 下。下面列出本轮的运行入口。

```powershell
$python = '$USER_HOME/Programs/Python/Python311/python.exe'
& $python -B tools/run_operand_beats_connected_r2.py --variant queued --case normal --attempt 2
& $python -B tools/run_operand_beats_connected_r2.py --variant queued --case head352 --attempt 1
& $python -B tools/run_operand_beats_connected_r2.py --variant queued --case early_identity --attempt 1
& $python -B tools/run_operand_beats_connected_r2.py --variant queued --case faults --attempt 1
& $python -B tools/run_operand_beats_connected_r2.py --variant queued --case shapes --attempt 1
& $python -B tools/run_operand_pv_region_connected_r1.py --variant region --case head352 --attempt 1
& $python -B tools/run_pv_packed_store_r1.py --attempt 1
& $python -B tools/run_operand_banking_physical_r1.py --attempt 1
```

整核综合与 5 ns 映射的精确 Tcl 及命令位于 R18 整核原生结果（原档未收录）。V 授权、R20 反例及 DSP 单元见 顺序控制器（原档未收录）。8/10 ns 静态检查按固定策略只读取合格闭合的布线检查点。 时钟条件（原档未收录）

## 可独立复验的 CPU 分析

以下实际运行的 CPU 回放依赖已有冻结证据。它们写入新的报告目录，在同一目录已有结果时分配新的 `--attempt`。R18/R19 的原始 RTL 证据直接复用。

```powershell
& $python -B tools/audit_attention_structural_floor_r1.py --attempt 1
& $python -B tools/audit_pv_column_packing_r2.py --attempt 2
& $python -B tools/audit_pv_packed_credit_r1.py --attempt 1
& $python -B tools/audit_attention_export_floor_r1.py --attempt 1
& $python -B tools/audit_connected_phase_budget_r2.py --attempt 2
```

`audit_pv_column_packing_r1.py --attempt 1` 在全部包核对后的计数断言处失败，R2 修正点积与乘法的单位。`audit_connected_phase_budget_r1.py --attempt 1` 在重复夹具号断言处失败，R2 按完整帧所有者和标签对照。壳选择端口的预检查曾将 `.*` 连接误读为显式端口连接，随后改查生成的实际声明并通过。实际 V 输入、R18/R19 原生和旧 R15 封存没有被这些修正改写。
