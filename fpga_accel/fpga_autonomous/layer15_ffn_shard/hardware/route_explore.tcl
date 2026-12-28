set_param general.maxThreads 1
open_checkpoint board_placed.dcp
route_design -directive Explore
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
check_timing -verbose -file board_clock_coverage.rpt
if {$passed} {write_bitstream -force layer15_zcu102.bit}
exit
