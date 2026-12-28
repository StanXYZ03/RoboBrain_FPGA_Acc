if {$argc != 5} {error "usage: src out fixtures arm phase"}
set src [file normalize [lindex $argv 0]]
set out [file normalize [lindex $argv 1]]
set fixtures [file normalize [lindex $argv 2]]
set arm [lindex $argv 3]
set phase [lindex $argv 4]
if {$arm != "native" && $arm != "stream"} {error "invalid arm"}
if {$phase == "synth"} {
    open_project [file join $out project]
    set_top sparse24_gemv_matrix
    add_files [file join $src ${arm}.cpp] -cflags "-std=c++14 -ffp-contract=off -I$src"
    add_files -tb [file join $src test_gemv_matrix.cpp] -cflags "-std=c++14 -ffp-contract=off -DMATRIX_TEST=1 -I$src"
    open_solution solution1 -flow_target vivado
    set_part {xczu9eg-ffvb1156-2-e}
    create_clock -period 5 -name default
    set_clock_uncertainty 1.35
    csim_design -ldflags "-B/usr/bin" -argv "$fixtures $out/csim_results.csv cases_flat_rtl.txt"
    csynth_design
} elseif {$phase == "rtl"} {
    open_project [file join $out project]
    open_solution solution1
    cosim_design -rtl verilog -tool xsim -ldflags "-B/usr/bin" -argv "$fixtures $out/rtl_results.csv cases_flat_rtl.txt"
} else {error "invalid phase"}
exit
