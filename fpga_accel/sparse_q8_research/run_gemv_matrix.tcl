if {$argc != 4} {error "usage: source_dir output_dir fixtures matrix_flag"}
set src [file normalize [lindex $argv 0]]
set out [file normalize [lindex $argv 1]]
set fixtures [file normalize [lindex $argv 2]]
set matrix [lindex $argv 3]
if {$matrix != 0 && $matrix != 1} {error "invalid arm"}
open_project [file join $out project]
if {$matrix} {set_top sparse24_gemv_matrix} else {set_top sparse24_gemv_tile}
add_files [file join $src sparse_gemv_matrix.cpp] -cflags "-std=c++14 -ffp-contract=off -I$src"
add_files -tb [file join $src test_gemv_matrix.cpp] -cflags "-std=c++14 -ffp-contract=off -DMATRIX_TEST=$matrix -I$src"
open_solution solution1 -flow_target vivado
set_part {xczu9eg-ffvb1156-2-e}
create_clock -period 5 -name default
set_clock_uncertainty 1.35
csim_design -ldflags "-B/usr/bin" -argv "$fixtures $out/csim_results.csv cases_rtl.txt"
csynth_design
cosim_design -rtl verilog -tool xsim -ldflags "-B/usr/bin" -argv "$fixtures $out/rtl_results.csv cases_rtl.txt"
exit
