"""Compare the generated Vivado PS/DMA metadata for the retained board shells."""

import argparse
import hashlib
import json
from pathlib import Path
from xml.etree import ElementTree


FPGA_LOCAL = Path(__file__).resolve().parents[2]
DMA_INTERFACE = {
    'C_INCLUDE_SG': 0,
    'C_SG_LENGTH_WIDTH': 23,
    'C_INCLUDE_MM2S': 1,
    'C_INCLUDE_S2MM': 1,
    'C_M_AXI_MM2S_ADDR_WIDTH': 40,
    'C_M_AXI_S2MM_ADDR_WIDTH': 40,
    'C_M_AXI_MM2S_DATA_WIDTH': 128,
    'C_M_AXI_S2MM_DATA_WIDTH': 128,
    'C_M_AXIS_MM2S_TDATA_WIDTH': 32,
    'C_S_AXIS_S2MM_TDATA_WIDTH': 32,
    'C_INCLUDE_MM2S_DRE': 0,
    'C_INCLUDE_S2MM_DRE': 0,
}


def source(path):
    raw = (FPGA_LOCAL / path).read_bytes()
    return raw, {'path': path.as_posix(), 'sha256': hashlib.sha256(raw).hexdigest()}


def topology(attempt):
    directory = Path(f'runs/layer15_full_shard_axis_bd_r{attempt}/p/layer15_zcu102.srcs/sources_1/bd/layer15_zcu102')
    hwh, hwh_source = source(directory / 'hw_handoff/layer15_zcu102.hwh')
    _, ps_source = source(directory / 'ip/layer15_zcu102_ps_0/psu_init.tcl')
    b = ElementTree.fromstring(hwh)
    dma = b.find('.//MODULE[@INSTANCE="dma"]')
    ps = b.find('.//MODULE[@INSTANCE="ps"]')
    dma_params = {item.attrib['NAME']: item.attrib['VALUE'] for item in dma.findall('./PARAMETERS/PARAMETER')}
    low_ddr = [
        {key: item.attrib[key] for key in ('BASEVALUE', 'HIGHVALUE', 'MASTERBUSINTERFACE', 'SLAVEBUSINTERFACE')}
        for item in dma.findall('.//MEMRANGE[@ADDRESSBLOCK="HP0_DDR_LOW"]')
    ]
    windows = ps.findall('.//MEMRANGE[@INSTANCE="dma"]')
    window, = (item for item in windows if item.attrib['SLAVEBUSINTERFACE'] == 'S_AXI_LITE')
    control = {key: window.attrib[key] for key in ('BASEVALUE', 'HIGHVALUE', 'MASTERBUSINTERFACE')}
    expected_control = {'BASEVALUE': '0xA0000000', 'HIGHVALUE': '0xA0000FFF', 'MASTERBUSINTERFACE': 'M_AXI_HPM0_FPD'}
    if control != expected_control:
        raise ValueError(f'DMA control mapping changed for board design {attempt}')
    ddr_interfaces = {item['MASTERBUSINTERFACE'] for item in low_ddr}
    if ddr_interfaces != {'M_AXI_MM2S', 'M_AXI_S2MM'} or any(
        int(item['BASEVALUE'], 16) != 0 or int(item['HIGHVALUE'], 16) != 0x7fffffff
        or item['SLAVEBUSINTERFACE'] != 'S_AXI_HP0_FPD' for item in low_ddr
    ):
        raise ValueError(f'DMA DDR mapping changed for board design {attempt}')
    params = {name: int(dma_params[name]) for name in DMA_INTERFACE}
    if params != DMA_INTERFACE:
        raise ValueError(f'DMA interface changed for board design {attempt}')
    ethernet = ps.find('./PARAMETERS/PARAMETER[@NAME="PSU__ENET3__PERIPHERAL__ENABLE"]')
    ethernet_enabled = int(ethernet.attrib['VALUE'])
    if ethernet_enabled != 1:
        raise ValueError(f'GEM3 is disabled for board design {attempt}')
    return {
        'block_design_attempt': attempt,
        'hardware_metadata': hwh_source,
        'ps_initialization': ps_source,
        'ps_pl_clock_hz': int(ps.find('./PORTS/PORT[@NAME="pl_clk0"]').attrib['CLKFREQUENCY']),
        'gem3_enabled': ethernet_enabled,
        'dma_params': params,
        'control_window': control,
        'low_ddr_interfaces': low_ddr,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    suites = [topology(attempt) for attempt in (4, 5, 6)]
    if len({suite['ps_initialization']['sha256'] for suite in suites}) != 1:
        raise ValueError('Generated PS initialization differs between the board shells')

    board = Path('ports/layer15_fpga_shard_hybrid_r1')
    _, driver = source(board / 'robobrain_shard_uio.c')
    _, dtsi = source(board / 'robobrain-shard.dtsi')
    receipt = {
        'status': 'GENERATED_PS_DMA_METADATA_MATCH',
        'block_designs': suites,
        'board_linux_driver': driver,
        'board_device_tree_include': dtsi,
        'source_scope': 'Vivado metadata and PS initialization, prior to on-target kernel or hardware tests',
        'actual_program_operations': 0,
        'target_linux_boot_verified': False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as out:
        json.dump(receipt, out, indent=2)
        out.write('\n')


if __name__ == '__main__':
    main()
