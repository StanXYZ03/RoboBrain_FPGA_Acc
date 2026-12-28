set_param general.maxThreads 1
set_param synth.maxThreads 1
open_checkpoint mapped.dcp
if {abs([get_property PERIOD [get_clocks core_clk]]-5.0)>0.0001} {error {wrong clock}}
set_property HD.CLK_SRC BUFGCE_X0Y0 [get_ports clk]
opt_design
place_design
phys_opt_design
route_design
report_utilization -file routed_utilization.rpt
report_route_status -file route_status.rpt
report_timing -delay_type max -max_paths 12 -file routed_setup.rpt
report_timing -delay_type min -max_paths 12 -file routed_hold.rpt
report_timing_summary -file timing_summary.rpt
report_drc -file routed_drc.rpt
write_checkpoint routed.dcp
exit
