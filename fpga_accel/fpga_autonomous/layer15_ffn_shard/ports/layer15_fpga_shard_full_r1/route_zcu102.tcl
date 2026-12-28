report_utilization -file board_mapped_utilization.rpt
report_timing_summary -file board_mapped_timing_summary.rpt
report_drc -checks {MDRV-1 LUTLP-1} -file board_mapped_structural_drc.rpt
write_checkpoint board_mapped.dcp

set compute_clock_pin [get_pins -quiet compute/clk]
set compute_clock [get_clocks -of_objects $compute_clock_pin]
if {[llength $compute_clock] != 1 || abs([get_property PERIOD $compute_clock] - 5.0) > 0.05} {
    error "expected one 200 MHz PS clock at the compute endpoint, got $compute_clock"
}
opt_design
place_design
phys_opt_design
write_checkpoint board_placed.dcp
route_design
report_route_status -file board_route_status.rpt
report_utilization -file board_routed_utilization.rpt
report_timing_summary -file board_timing_summary.rpt
report_timing -delay_type max -max_paths 12 -file board_setup.rpt
report_timing -delay_type min -max_paths 12 -file board_hold.rpt
report_drc -file board_drc.rpt
write_checkpoint board_routed.dcp

set status [open board_sta.tsv w]
set passed 1
foreach kind {max min} {
    set paths [get_timing_paths -quiet -delay_type $kind -max_paths 1]
    if {[llength $paths] != 1} {error "missing $kind timing paths"}
    set slack [get_property SLACK $paths]
    puts $status "$kind $slack"
    if {$slack < 0} {set passed 0}
}
close $status
if {$passed} {write_bitstream -force layer15_zcu102.bit}
