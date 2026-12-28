# Run after create_zcu102_bd has validated and generated the project products.
if {[llength $wrapper] != 1} {error "expected one generated ZCU102 wrapper"}
read_verilog $wrapper
foreach file [lsort [glob *_ip.tcl]] {source $file}
read_verilog -sv [glob *.sv]
read_verilog shard_stream_bd.v
read_verilog layer15_zcu102_top.v
synth_design -top layer15_zcu102_top -part xczu9eg-ffvb1156-2-e -flatten_hierarchy none
source route_zcu102.tcl
exit
