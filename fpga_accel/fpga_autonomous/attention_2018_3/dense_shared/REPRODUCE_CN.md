# 离线复验

工作区使用 Vivado 2018.3，目标器件为 xczu9eg-ffvb1156-2-e。结项包的文件与 SHA256 列在 FPGA_HANDOFF_RESULT.json，报告中的路径还可回到保留的原始工作区。

复验已连接的静态 FP32 原生仿真时，复制交付包 native 目录到一个新目录，再从该副本执行以下命令。原目录保留作证据。

~~~powershell
& '$VIVADO_HOME/bin/xelab.bat' xil_defaultlib.tb_fullwidth_shared_array_r1 xil_defaultlib.glbl -prj unit.prj -L unisims_ver -L xpm -L floating_point_v7_1_7 -L floating_point_v7_0_15 -mt 2 -s unit
& '$VIVADO_HOME/bin/xsim.bat' unit -runall
~~~

仿真先核对共享阵列的整数输出，再逐位核对两个静态矩阵的 208 个 FP32 包。预期标记为 SHARED_ARRAY_PASS 与 SHARED_STATIC_FP_PASS。输出含 20,480 个有效 FP32 元素与 4,480 个填充元素。定点夹具和 FP32 金值一起固定，接续数据和真实板上测量需要另行采集。

HLS 和仿真的原始启动命令保存在 evidence 下的结构化试验记录。原生文件里的浮点 IP 包装和工具目录绝对路径按这台个人主机生成。已校验的包用于离线复验、性能边界核对和交接。
