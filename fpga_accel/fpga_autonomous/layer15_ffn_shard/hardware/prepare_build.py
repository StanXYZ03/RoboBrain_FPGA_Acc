import argparse
from pathlib import Path
from shutil import copy2, copytree

PACKAGE = Path(__file__).resolve().parent
ARCHIVE = PACKAGE.parent
REFERENCE = ARCHIVE / "ports/layer15_fpga_shard_full_r1"


def prepare(work: Path, board: bool) -> None:
    work.mkdir(parents=True, exist_ok=False)
    for directory in ("rtl", "ip"):
        for path in sorted((PACKAGE / directory).iterdir()):
            copy2(path, work / path.name)
    copy2(PACKAGE / "constraints/core.xdc", work / "core.xdc")
    for name in ("synth_core.tcl", "generate_simulation.tcl", "clock_177mhz.tcl", "generate_bit.tcl"):
        copy2(PACKAGE / name, work / name)
    copytree(ARCHIVE / "benches", work / "benches")
    if not board:
        return

    rtl = (work / "shard_stream_bd.v").read_text(encoding="utf-8")
    ports, end, _ = rtl.partition("\n);")
    if not end or ports.count("module shard_stream_bd") != 1:
        raise ValueError("could not identify the compute partition ports")
    stub = ports.replace("module shard_stream_bd", "(* black_box *) module shard_stream_bd", 1)
    (work / "shard_stream_bd_stub.v").write_text(stub + "\n);\nendmodule\n", encoding="utf-8")
    bd = (REFERENCE / "create_zcu102_bd.tcl").read_text(encoding="utf-8").rstrip()
    bd, exit_command = bd.rsplit("\n", 1)
    if exit_command != "exit":
        raise ValueError("unexpected block design build script")
    bd = bd.replace("create_project layer15_zcu102 p ", "create_project layer15_zcu102 p_shell ")
    shell = (REFERENCE / "synth_zcu102_shell.tcl").read_text(encoding="utf-8")
    (work / "synth_shell.tcl").write_text(bd + "\n" + shell, encoding="utf-8")
    for name in ("assemble_zcu102_partitions.tcl", "route_zcu102.tcl"):
        copy2(REFERENCE / name, work / name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage the archived FFN sources into a new build directory.")
    parser.add_argument("work", type=Path)
    parser.add_argument("--board", action="store_true", help="also stage the ZCU102 PS/DMA integration")
    args = parser.parse_args()
    prepare(args.work, args.board)


if __name__ == "__main__":
    main()
