set_param general.maxThreads 1
create_project layer15_shard_sim sim_ip -part xczu9eg-ffvb1156-2-e
set_property target_language Verilog [current_project]
foreach file [lsort [glob *_ip.tcl]] {source $file}
generate_target simulation [get_ips]
export_ip_user_files -of_objects [get_ips] -no_script -sync -force -quiet
foreach ip [get_ips] {
    set name [get_property NAME $ip]
    set wrapper [file join sim_ip layer15_shard_sim.srcs sources_1 ip $name sim "$name.vhd"]
    if {![file isfile $wrapper]} {error "missing generated simulation wrapper $wrapper"}
    file copy -force $wrapper [file tail $wrapper]
}
set part_lib [file join $::env(XILINX_VIVADO) data verilog src glbl.v]
file copy -force $part_lib glbl.v
exit
