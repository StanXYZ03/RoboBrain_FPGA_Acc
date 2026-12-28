set_param general.maxThreads 1
set_param synth.maxThreads 1
open_checkpoint shell_mapped.dcp
set partition [get_cells -quiet -filter {NAME == compute && IS_BLACKBOX == 1}]
if {[llength $partition] != 1} {error "expected one compute partition black box, found $partition"}
read_checkpoint -cell [lindex $partition 0] compute_mapped.dcp
set unresolved [get_cells -hierarchical -filter {IS_BLACKBOX == 1}]
if {[llength $unresolved] != 0} {error "black boxes remain after assembly: $unresolved"}
source route_zcu102.tcl
exit
