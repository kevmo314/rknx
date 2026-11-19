#!/usr/bin/env python3
"""Split one RKNRV core firmware image into barrier segments and hardware tasks.

  python3 tools/fw_tasks.py model.rknn --shape 1 --core 7 [--layer 1]

Firmware layout (load_llm graphs, toolkit 1.1.0): main() calls ~4-layer functions of straight-line code; the
most-called helper is the 8-core RCCL barrier. Inside a layer the code is a sequence of hardware tasks, each
ending in a spin on CSR 0x7d0 (engine done): CNA 0xfff04xxx / DPU 0xfff05xxx / 0xfff01,0xfff03 register writes,
RVV vle32/vse32 descriptor-block copies, kick, wait. Tasks that read the runtime scalars at 0x72f4/0x72f8/0x72fc
(Th/Tc/Ts) belong to exAttention (RoPE, KV write, QK/softmax/AV).
"""
import argparse
import json
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

from rknx_tool import OBJCOPY, OBJDUMP

TOOLS = Path(__file__).resolve().parent
INS = re.compile(r"^\s*([0-9a-f]+):\s+[0-9a-f]+\s+(\S+)\s*(.*)$")


def disasm(rknn: Path, shape: int, core: int, td: Path):
    if not OBJCOPY or not OBJDUMP:
        raise RuntimeError("Set RKNRV_TOOLCHAIN_ROOT_PATH or add llvm-objcopy and llvm-objdump to PATH.")
    subprocess.run([sys.executable, str(TOOLS / "rknx_tool.py"), "extract-fw", str(rknn), str(td)],
                   check=True, stdout=subprocess.DEVNULL)
    blob = next(b for b in json.loads((td / "manifest.json").read_text())["blobs"]
                if b["shape"] == shape and b["core"] == core)
    data = (td / f"shape{shape}_core{core}.bin").read_bytes()[blob["text_offset"]:].rstrip(b"\0")
    data += b"\0" * (-len(data) % 4)
    (td / "c.bin").write_bytes(data)
    subprocess.run([OBJCOPY, "-I", "binary", "-O", "elf32-littleriscv", "--rename-section",
                    ".data=.text,alloc,load,readonly,code,contents", str(td / "c.bin"), str(td / "c.elf")], check=True)
    out = subprocess.run([OBJDUMP, "-d", "--mattr=+m,+f,+v,+zicsr,+zvfh", str(td / "c.elf")],
                         check=True, capture_output=True, text=True).stdout
    return [(int(m[1], 16), m[2], m[3]) for m in map(INS.match, out.splitlines()) if m]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rknn", type=Path)
    ap.add_argument("--shape", type=int, default=1)
    ap.add_argument("--core", type=int, default=7)
    ap.add_argument("--layer", type=int, default=1, help="which big (per-layer) block to detail")
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as td:
        ins = disasm(a.rknn, a.shape, a.core, Path(td))
    targets = Counter(re.search(r"\+(0x[0-9a-f]+)>", x[2])[1] for x in ins if x[1] == "jalr" and "+0x" in x[2])
    barrier = targets.most_common(1)[0][0]
    calls = [i for i, x in enumerate(ins) if x[1] == "jalr" and barrier in x[2]]
    waits = sum(1 for x in ins if x[1] == "csrr" and "0x7d0" in x[2])
    blocks = [(calls[k], calls[k + 1]) for k in range(len(calls) - 1) if calls[k + 1] - calls[k] > 5000]
    print(f"{a.rknn.name} shape {a.shape} core {a.core}: {len(ins)} insns, {waits} hardware tasks, "
          f"{len(calls)} barrier calls (helper {barrier}), {len(blocks)} layer blocks")
    lo, hi = blocks[a.layer]
    tasks, cur = [], []
    for x in ins[lo:hi]:
        cur.append(x)
        if x[1] == "csrr" and "0x7d0" in x[2]:
            tasks.append(cur)
            cur = []
    dyn = [i for i, t in enumerate(tasks) if any(x[1] == "lw" and re.search(r"0x2f[48c]\(", x[2]) for x in t)]
    print(f"layer block {a.layer}: {len(tasks)} tasks; Th/Tc/Ts-dependent tasks: {dyn}")
    for i, t in enumerate(tasks):
        mmio = Counter(x[2].split(",")[1].strip() for x in t if x[1] == "lui" and ", 0xfff" in x[2])
        print(f"  task {i:3d} @{t[0][0]:6x} insns={len(t):4d} rvv={sum(x[1].startswith('v') for x in t):3d} "
              f"{'dyn ' if i in dyn else '    '}{dict(mmio)}")


if __name__ == "__main__":
    main()
