# Offline implementation only. No bitstream or hardware-manager commands.
proc implement_system {run_dir} {
    set_param general.maxThreads 2
    open_project [file join $run_dir validation project stream6_system.xpr]
    set bd [get_files stream6_system.bd]
    set wrapper [make_wrapper -files $bd -top]
    add_files -norecurse $wrapper
    set_property top stream6_system_wrapper [current_fileset]
    update_compile_order -fileset sources_1
    set_property strategy Flow_PerfOptimized_high [get_runs synth_1]
    launch_runs synth_1 -jobs 2
    wait_on_run synth_1
    if {[get_property PROGRESS [get_runs synth_1]] ne "100%"} {
        error "Full-system synthesis failed: [get_property STATUS [get_runs synth_1]]"
    }
    open_run synth_1
    report_utilization -file [file join $run_dir synth_utilization.rpt]
    report_timing_summary -file [file join $run_dir synth_timing.rpt]
    close_design
    puts "STREAM6_SYSTEM_SYNTH=PASS"
    set_property strategy Performance_Explore [get_runs impl_1]
    launch_runs impl_1 -to_step route_design -jobs 2
    wait_on_run impl_1
    if {[get_property PROGRESS [get_runs impl_1]] ne "100%"} {
        error "Full-system route failed: [get_property STATUS [get_runs impl_1]]"
    }
    open_run impl_1
    report_utilization -file [file join $run_dir routed_utilization.rpt]
    report_timing_summary -max_paths 20 -file [file join $run_dir routed_timing.rpt]
    report_route_status -file [file join $run_dir routed_status.rpt]
    report_drc -file [file join $run_dir routed_drc.rpt]
    report_methodology -file [file join $run_dir routed_methodology.rpt]
    check_timing -verbose -file [file join $run_dir check_timing.rpt]
    write_checkpoint [file join $run_dir stream6_system_routed.dcp]
    set setup [get_timing_paths -quiet -setup -max_paths 1]
    set hold [get_timing_paths -quiet -hold -max_paths 1]
    if {[llength $setup] == 0 || [llength $hold] == 0} {error "No timed setup/hold paths"}
    set wns [get_property SLACK [lindex $setup 0]]
    set whs [get_property SLACK [lindex $hold 0]]
    set unrouted [llength [get_nets -quiet -hierarchical -filter {ROUTE_STATUS == UNROUTED || ROUTE_STATUS == PARTIAL}]]
    set out [open [file join $run_dir implementation_metrics.csv] w]
    puts $out "metric,value"
    puts $out "setup_slack_ns,$wns"
    puts $out "hold_slack_ns,$whs"
    puts $out "unrouted_nets,$unrouted"
    puts $out "bitstream_generated,0"
    puts $out "board_programmed,0"
    close $out
    puts "STREAM6_SYSTEM_ROUTE=COMPLETE WNS=$wns WHS=$whs UNROUTED=$unrouted"
    close_project
}

if {$argc != 1} {error "usage: implement_system.tcl RUN_DIR"}
if {[catch {implement_system [file normalize [lindex $argv 0]]} message options]} {
    puts stderr "STREAM6_SYSTEM_IMPL=FAIL: $message"
    puts stderr [dict get $options -errorinfo]
    exit 1
}
exit 0
