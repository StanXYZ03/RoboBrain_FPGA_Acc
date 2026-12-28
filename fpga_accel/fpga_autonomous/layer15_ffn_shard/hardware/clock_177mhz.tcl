set_param general.maxThreads 1
open_checkpoint original_board_routed.dcp
set mmcm [get_cells -hierarchical -quiet -filter {REF_NAME =~ MMCME*_ADV && NAME =~ *pl_clock*}]
if {[llength $mmcm] != 1} {error "expected exactly one PL clock MMCM, saw $mmcm"}
set input_period [get_property CLKIN1_PERIOD $mmcm]
set feedback [get_property CLKFBOUT_MULT_F $mmcm]
set input_divider [get_property DIVCLK_DIVIDE $mmcm]
set compute [get_pins compute/clk]
set original [get_clocks -of_objects $compute]
if {[llength $original] != 1 || abs([get_property PERIOD $original]-5.0)>0.05} {
    error "the original compute clock is not the validated 200 MHz clock"
}
set target_divider 6.750
set_property CLKOUT0_DIVIDE_F $target_divider $mmcm
if {abs([get_property CLKOUT0_DIVIDE_F $mmcm]-$target_divider)>0.001} {error "MMCM did not accept hardware divider"}
report_timing_summary -file board_timing_summary.rpt
set changed [get_clocks -of_objects $compute]
set target_period [expr {$input_period*$input_divider*$target_divider/$feedback}]
if {[llength $changed] != 1 || abs([get_property PERIOD $changed]-$target_period)>0.015} {
    error "clock engine did not derive the hardware divider at the compute endpoint"
}
set clock_file [open clock.tsv w]
puts $clock_file "input_period_ns $input_period"
puts $clock_file "input_divider $input_divider"
puts $clock_file "feedback_multiplier $feedback"
puts $clock_file "output_divider [get_property CLKOUT0_DIVIDE_F $mmcm]"
puts $clock_file "compute_period_ns [get_property PERIOD $changed]"
close $clock_file
report_clocks -file board_clocks.rpt
check_timing -verbose -file board_clock_coverage.rpt
report_route_status -file board_route_status.rpt
report_utilization -file board_routed_utilization.rpt
report_timing -delay_type max -max_paths 12 -file board_setup.rpt
report_timing -delay_type min -max_paths 12 -file board_hold.rpt
report_drc -file board_drc.rpt
write_checkpoint board_routed.dcp
exit
