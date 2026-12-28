set run [file normalize [lindex $argv end]]
set sources [file join $run sources]
cd $run
open_project [file join $run project]
set_top ddr_read_probe
add_files [file join $sources src ddr_read_probe.cpp] -cflags "-std=c++14 -I[file join $sources src]"
add_files -tb [file join $sources tb test_probe.cpp] -cflags "-std=c++14 -I[file join $sources src]"
open_solution solution1 -flow_target vivado
set_part {xczu9eg-ffvb1156-2-e}
create_clock -period 5.0 -name default
csim_design -ldflags "-B/usr/bin/ /lib/x86_64-linux-gnu/libgmp.so.10"
csynth_design
cosim_design -rtl verilog -trace_level all -ldflags "-B/usr/bin/ /lib/x86_64-linux-gnu/libgmp.so.10"
if {[info exists ::env(RBPROBE_EXPORT_IP)] && $::env(RBPROBE_EXPORT_IP) eq "1"} {
    export_design -rtl verilog -format ip_catalog -vendor robobrain.local -library hls \
        -ipname ddr_read_probe -version 1.0 -display_name "RoboBrain DDR Read Probe" \
        -description "Read-only six-port bandwidth probe, runtime1/2/4/6 enable" \
        -output [file join $run ddr_read_probe_ip.zip]
}
exit
