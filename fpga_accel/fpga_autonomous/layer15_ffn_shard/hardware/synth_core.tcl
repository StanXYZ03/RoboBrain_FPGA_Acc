set_param general.maxThreads 1
set_param synth.maxThreads 1
create_project layer15_shard p -part xczu9eg-ffvb1156-2-e
set_property target_language Verilog [current_project]
foreach file [lsort [glob *_ip.tcl]] {source $file}
read_verilog -sv [glob *.sv]
if {[file exists shard_stream_bd.v]} {read_verilog shard_stream_bd.v}
read_xdc -mode out_of_context core.xdc
synth_design -top shard_stream_bd -generic BATCH=1 -part xczu9eg-ffvb1156-2-e -mode out_of_context -flatten_hierarchy none
report_utilization -file mapped_utilization.rpt
report_utilization -hierarchical -hierarchical_depth 3 -file mapped_hierarchy.rpt
report_timing -delay_type max -max_paths 12 -file mapped_setup.rpt
report_timing -delay_type min -max_paths 12 -file mapped_hold.rpt
report_timing_summary -file mapped_timing_summary.rpt
report_drc -checks {MDRV-1 LUTLP-1} -file mapped_structural_drc.rpt
set f [open mapped_primitives.tsv w]
foreach name {RAMB36E2 RAMB18E2 DSP48E2} {
    puts $f "$name [llength [get_cells -hierarchical -filter "REF_NAME == $name"]]"
}
puts $f "blackboxes [llength [get_cells -hierarchical -filter {IS_BLACKBOX == 1}]]"
puts $f "latches [llength [get_cells -hierarchical -filter {REF_NAME =~ LD*}]]"
close $f
write_checkpoint compute_mapped.dcp

set endpoints [get_pins -hier -quiet -filter {DIRECTION == IN && NAME =~ *lane_pair/saved_dot_reg*/CE}]
set feedback [get_cells -hier -quiet -filter {NAME =~ */projection/receive_second_reg* || NAME =~ receive_second_reg*}]
set upstream {}
if {[llength $endpoints]} {
    set upstream [all_fanin -flat -startpoints_only -to $endpoints]
}
set f [open delta_slot_cone.tsv w]
puts $f "saved_dot_enable_pins [llength $endpoints]"
puts $f "projection_retire_phase_cells [llength $feedback]"
puts $f "retire_phase_startpoints_to_saved_dot_enable [llength [filter $upstream {NAME =~ */projection/receive_second_reg* || NAME =~ receive_second_reg*}]]"
close $f

exit
