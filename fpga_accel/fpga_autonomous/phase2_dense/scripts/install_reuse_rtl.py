"""Install actual weight-reuse RTL in a prepared private HLS simulation.

No HLS behavioral-bridge latency/resource estimates are valid afterwards.
Retain all old files and record every observer-only change and RTL SHA.
"""
import argparse,hashlib,json,re,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args()
    if not re.fullmatch('[A-Za-z0-9_]+',a.run):raise ValueError('run')
    run=ROOT/'artifacts'/a.run;assert json.loads((run/'setup.json').read_text())['returncode']==0
    out=run/'rtl_replacement';out.mkdir(exist_ok=False);shutil.copyfile(__file__,out/'installer.py')
    rtl=run/'hls_project/solution/sim/verilog';bridge=rtl/'resident_gemm_reuse_dot_bridge.v'
    raw=bridge.read_text();declared=set(re.findall(r'^(?:input|output)\s+(?:\[[^\]]+\]\s*)?(\w+)\s*;',raw,re.M))
    expected={'ap_clk','ap_rst','ap_start','ap_done','ap_continue','ap_idle','ap_ready','p_read'}
    for name,direction in [('weights_stream','read'),('contexts','read'),('pairs','write'),('context_count','read')]:
        expected|={name+'_'+s for s in ['num_data_valid','fifo_cap',direction,('dout'if direction=='read'else'din'),('empty_n'if direction=='read'else'full_n')]}
    assert declared==expected,(declared^expected)
    for direction,width,name in [('input',2175,'weights_stream_dout'),('input',1158,'contexts_dout'),('output',114,'pairs_din'),('input',31,'context_count_dout'),('input',29,'p_read')]:
        assert re.search(direction+r'\s+\['+str(width)+r':0\]\s+'+name,raw),(name,width)
    shutil.copyfile(bridge,out/'original_bridge.v.txt');before=sha(bridge)
    adapter=ROOT/'src/reuse_hls_adapter.sv';shutil.copyfile(adapter,bridge)
    core=rtl/'custom_packed_core';core.mkdir(exist_ok=False)
    for name in('packed_mac_probe.sv','packed_dot_tile.sv'):shutil.copyfile(ROOT/'src'/name,core/name)
    control=ROOT/'src/reuse_bridge_adapter.sv';text=control.read_text()
    assert text.count('module resident_gemm_reuse_dot_bridge(')==1
    (core/'reuse_bridge_control.sv').write_text(text.replace('module resident_gemm_reuse_dot_bridge(','module reuse_bridge_control(',1))
    changes=[]
    for name in('AESL_deadlock_detector.v','AESL_deadlock_report_unit.v','dataflow_monitor.sv'):
        path=rtl/name
        if not path.exists():continue
        text=path.read_text();old=sha(path);shutil.copyfile(path,out/(name+'.original.txt'));disabled=[]
        if name=='dataflow_monitor.sv':
            for kind in('module','upc_loop','seq_loop'):
                ids=set(re.findall(r'assign '+kind+r'_intf_(\d+)\.[^\n]*reuse_dot_bridge_U0\.(?:grp_reuse_dot_bridge_Pipeline_|ap_ST_fsm|ap_CS_fsm)',text))
                for index in ids:
                    aliases=([f'module_intf_{index}',f'module_monitor_{index}',f'mstatus_csv_dumper_{index}']if kind=='module'else
                        [f'{kind}_intf_{index}',f'{kind}_monitor_{index}',f'{kind}_csv_dumper_{index}'])
                    pattern=re.compile(r'\b(?:'+'|'.join(aliases)+r')\b')
                    text=''.join(line for line in text.splitlines(keepends=True)if not pattern.search(line));disabled+=aliases
            assert disabled,'Expected obsolete private C profiling objects'
        counts={}
        for old_signal,new_signal in [('weights_stream_blk_n','weights_ready_for_monitor'),('contexts_blk_n','contexts_ready_for_monitor'),('pairs_blk_n','pairs_ready_for_monitor'),('context_count_blk_n','count_ready_for_monitor')]:
            pattern=r'(AESL_inst_resident_gemm\.[\w.]*\.reuse_dot_bridge_U0)(?:\.grp_reuse_dot_bridge_Pipeline_\w+)?\.'+old_signal
            text,n=re.subn(pattern,r'\1.'+new_signal,text);counts[old_signal]=n
        assert all(counts.values()),(name,counts)
        assert not re.search(r'reuse_dot_bridge_U0\.(?:grp_reuse_dot_bridge_Pipeline_|ap_ST_fsm|ap_CS_fsm)',text)
        path.write_text(text);changes.append(dict(file=name,before_sha256=old,after_sha256=sha(path),replacements=counts,
            removed_obsolete_private_profiling_objects=disabled,scope='Simulation observers only; numeric/AXI/reference/timeout checks retained'))
    prj=rtl/'resident_gemm.prj';shutil.copyfile(prj,out/'original.prj.txt')
    with prj.open('a')as f:
        for name in('packed_mac_probe.sv','packed_dot_tile.sv','reuse_bridge_control.sv'):f.write('sv xil_defaultlib "custom_packed_core/'+name+'"\n')
    inputs=[adapter,control,ROOT/'src/packed_mac_probe.sv',ROOT/'src/packed_dot_tile.sv']
    result=dict(status='INSTALLED_NOT_YET_VERIFIED',scope='Weight-group reuse controller and actual packed dot RTL replace one behavioral C bridge',
        ports=sorted(declared),original_bridge_sha256=before,replacement_sha256=sha(bridge),observer_changes=changes,
        inputs={str(p.relative_to(ROOT)):sha(p)for p in inputs},actual_core_sha256={p.name:sha(p)for p in core.glob('*.sv')},
        control_module_rename='Source module name only changed to reuse_bridge_control in private copy; SHA recorded',
        raw_hls_estimates_valid_for_hybrid=False,installer_sha256=sha(Path(__file__)))
    (out/'REPLACEMENT.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(status=result['status'],ports=len(declared))))
if __name__=='__main__':main()
