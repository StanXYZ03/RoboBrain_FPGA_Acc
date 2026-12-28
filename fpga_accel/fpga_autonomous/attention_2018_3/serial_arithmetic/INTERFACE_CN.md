# 接口与复验

入口 `physical/paired_mode_scaled_mac_r3.sv`。W40 使用 `w[15:0]`、`dot[20:0]` 和 `radix[7:0]`，每次接收一个 W40 标量。静态使用两组权重、点积与已有 FP32 结果，共用激活尺度 `a[31:0]` 和身份标签。第二组在第一次接收时锁存，且会在下一流水空位发射。所有出口遵循 `out_valid && out_ready`。结果包 `{tag[15:0],good[1:0],high[39:0],low[39:0]}`。在途计数为零才允许切模式，`rst` 清空两半和所有未退役结果。请求/行/代次的所有权与错误撤销仍由上游核维护。

在 Vivado 2018.3 打开 `physical/routed.dcp` 查看布局和布线。需重跑 CAD 时把 `physical` 复制到新的短路径工作目录，遵循工作区的单作业策略，然后运行其中的 `synth.tcl` 和 `route.tcl`。

复制 `gate` 或 `restart/gate` 到新的短路径并使用下列命令，复位夹具选择 `tb_serialized_abort_r3`。

~~~powershell
$top='tb_scale_pair_compare_r1'
& '$VIVADO_HOME/bin/xelab.bat' "xil_defaultlib.$top" xil_defaultlib.glbl -prj unit.prj -L unisims_ver -L unimacro_ver -L secureip -mt 2 -s unit
& '$VIVADO_HOME/bin/xsim.bat' unit -runall
~~~

静态夹具 `static` 使用顶层 `tb_fullwidth_shared_array_r1`，库参数 `-L floating_point_v7_1_7 -L floating_point_v7_0_15 -L unisims_ver -L xpm`。使用 `native` 可分别运行原生对照片段。原始命令和日志见证据目录。
