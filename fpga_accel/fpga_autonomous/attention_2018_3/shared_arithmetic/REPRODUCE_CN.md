# 复验

使用 Vivado 2018.3 打开 physical/b/routed.dcp 可复核候选算术部件。
`physical/a` 和 `physical/b` 还保存用于重建的源码、IP 生成 Tcl、5 ns 约束、综合与布线 Tcl。按本机一个 CAD 进程和工作区临时目录的约定在副本中依次运行 `synth.tcl`、`route.tcl`。
复制 routed_replay/b 到新的本机目录，从该副本执行下列命令。原目录保留作证据。

~~~powershell
& '$VIVADO_HOME/bin/xelab.bat' xil_defaultlib.tb_scale_pair_compare_r1 xil_defaultlib.glbl -prj unit.prj -L unisims_ver -L unimacro_ver -L secureip -mt 2 -s unit
& '$VIVADO_HOME/bin/xsim.bat' unit -runall
~~~

两模式各报告一条 ROUTED_WAVE，两条的 diffs 均应为 0。日志最后显示 4,096 个输入命令与 8,192 个标量检查。对照在 routed_replay/a。

将 `connected/attention` 或 `connected/static` 复制到一个新的短路径目录，依次运行下列命令。静态矩阵选择 `tb_fullwidth_shared_array_r1`，注意力选择 `tb_live_shared_attention_r1`。和 `START.json` 的输入哈希及保留的原始日志核对。

~~~powershell
$top = 'tb_live_shared_attention_r1'
& '$VIVADO_HOME/bin/xelab.bat' "xil_defaultlib.$top" xil_defaultlib.glbl -prj unit.prj -L floating_point_v7_1_7 -L floating_point_v7_0_15 -L unisims_ver -L xpm -mt 2 -s unit
& '$VIVADO_HOME/bin/xsim.bat' unit -runall
~~~

注意力的 `PASS K128_RESIDENT_POST_K32_HEAD` 与静态矩阵的 `SHARED_STATIC_FP_PASS packets208 scalar24960` 为两条独立的夹具通过记录，完整回归脚本也在 `reproduction` 留档。机器交接清单记录所有文件的 SHA256 与工作区原始路径。
