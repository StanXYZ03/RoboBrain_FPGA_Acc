if {[llength $wrapper] != 1} {error "expected one generated ZCU102 wrapper"}
read_verilog $wrapper
read_verilog shard_stream_bd_stub.v
read_verilog layer15_zcu102_top.v
synth_design -top layer15_zcu102_top -part xczu9eg-ffvb1156-2-e -flatten_hierarchy none
set partition [get_cells -quiet -filter {NAME == compute && IS_BLACKBOX == 1}]
if {[llength $partition] != 1} {error "expected one compute partition black box, found $partition"}
report_utilization -file shell_mapped_utilization.rpt
write_checkpoint shell_mapped.dcp
exit
