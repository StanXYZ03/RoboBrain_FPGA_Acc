set fp [open [file join $::env(XILINX_VIVADO) scripts/rt/data/unimacro/unimacro_verilog.tcl] r]
set bytes [string length [read $fp]]
close $fp
set fp [open [file join $::env(XILINX_VIVADO) scripts/rt/fpga_tcl/rtSynthCleanup.tcl] r]
set bytes [string length [read $fp]]
close $fp
set fp [open [file join $::env(XILINX_VIVADO) scripts/rt/data/retarget/retarget_vhdl.tcl] r]
set bytes [string length [read $fp]]
close $fp
set_param general.maxThreads 1
set_param synth.maxThreads 1
create_project mixed p -part xczu9eg-ffvb1156-2-e
set_property target_language Verilog [current_project]
foreach file [lsort [glob *_ip.tcl]] {source $file}
read_verilog [glob *.v]
read_verilog -sv [glob *.sv]
read_xdc -mode out_of_context core.xdc
synth_design -top scale_pair_compare_r1 -part xczu9eg-ffvb1156-2-e -mode out_of_context -flatten_hierarchy rebuilt
report_utilization -file mapped_utilization.rpt
report_timing -delay_type max -max_paths 8 -file mapped_setup.rpt
set f [open MAPPED_PRIMITIVES.tsv w]
foreach r {DSP48E2 RAMB18E2 RAMB36E2} {
 puts $f "$r [llength [get_cells -hierarchical -filter "REF_NAME == $r"]]"
}
puts $f "blackboxes [llength [get_cells -hierarchical -filter {IS_BLACKBOX == 1}]]"
puts $f "latches [llength [get_cells -hierarchical -filter {REF_NAME =~ LD*}]]"
close $f
write_checkpoint mapped.dcp
exit
