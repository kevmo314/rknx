#!/usr/bin/env python3
"""
RKNX (.rknn) Container Inspector, RV32V Firmware Disassembler, & Binary Patcher.

Reverse-engineered RKNX binary layout (P1 / H1 rv32imfv_zicsr_zvfh):
  [0x000..0x050] Outer Header (80 bytes):
    0x00: b"RKNX\x00\x00\x00\x00"
    0x38: u64 header_fb_size    (size of Header FlatBuffer starting at 0x50)
    0x40: u64 cmd_base          (byte offset of embedded RISC-V firmware command region)
    0x48: u64 host_header_size  (size of HostHeader region following Header FlatBuffer)
  [0x050..sub_hdr_off] Header FlatBuffer + HostHeader
    where sub_hdr_off = 0x50 + header_fb_size + host_header_size
  [sub_hdr_off..sub_hdr_off+0x58] RKNX_SUB Header (88 bytes):
    +0x00: b"RKNX_SUB"
    +0x08: u64 sub_fb_size
    +0x10: u64 command_size     (cmd_base + command_size == EOF)
    +0x18: u64 sub_pad
    +0x58: SubModel FlatBuffer root (ComputeGraphs[shape].Tasks[core].Commands[0])
  [cmd_base..EOF] Raw RV32IMFV_ZICSR_ZVFH (H1) firmware blobs (generate_model.bin):
    Ordered sequentially by core (0..7), then by dynamic shape (0..num_shapes-1),
    each 512-byte (0x200) aligned.
"""
import argparse
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

def find_llvm_tool(name: str) -> str | None:
    root = os.environ.get("RKNRV_TOOLCHAIN_ROOT_PATH")
    if root:
        path = Path(root).expanduser() / "bin" / name
        if path.is_file():
            return str(path)
    return shutil.which(name)


OBJCOPY = find_llvm_tool("llvm-objcopy")
OBJDUMP = find_llvm_tool("llvm-objdump")

# _start signature in boot/startup.nrvS:
#   lui t0, 0xfff02; addi t0, t0, 0x400; lui t1, 0x3c; addi t1, t1, -0x55c
START_SIG = bytes.fromhex("b722f0ff9382024037c30300130343aa")
# Per-image header: b"NNRV" + u32 version (2) + u32 text_offset (e.g. 0xa360)
NNRV_MAGIC = b"NNRV\x02\x00\x00\x00"


def parse_rknx(data: bytes) -> dict:
    if len(data) < 0x60 or data[:4] != b"RKNX":
        raise ValueError("Invalid RKNX magic")

    hdr_fb_sz, cmd_base, hh_sz = struct.unpack_from("<QQQ", data, 0x38)
    sub_hdr_off = 0x50 + hdr_fb_sz + hh_sz
    sub_magic = data[sub_hdr_off : sub_hdr_off + 8]
    if sub_magic != b"RKNX_SUB":
        raise ValueError(f"Expected RKNX_SUB at 0x{sub_hdr_off:x}, found {sub_magic!r}")

    sub_fb_sz, cmd_sz, sub_pad = struct.unpack_from("<QQQ", data, sub_hdr_off + 8)
    sub_fb_off = sub_hdr_off + 0x58
    if sub_fb_off + sub_fb_sz + sub_pad != cmd_base:
        raise ValueError("RKNX_SUB FlatBuffer boundary mismatch with cmd_base")
    if cmd_base + cmd_sz != len(data):
        raise ValueError("RKNX command section boundary mismatch with file length")

    try:
        from rknn.fbs import Header, SubModel
    except ImportError as exc:
        raise RuntimeError("Run with a Python environment containing the RKNN3 Toolkit FlatBuffer bindings (rknn.fbs).") from exc

    hdr = Header.Header.GetRootAs(data, 0x50)
    sm = SubModel.SubModel.GetRootAs(data, sub_fb_off)

    num_shapes = sm.ComputeGraphsLength()
    num_cores = sm.NpuNumberPerVrv()

    # Locate each (core, shape) firmware image. Every image starts with an "NNRV" v2 header
    # (u32 magic, u32 version=2, u32 text_offset, ...). Images are laid out core-major, shape-minor,
    # and Commands(0).Offset() is relative to that core's base. Core regions are NOT simply the sum
    # of their command sizes (core 0 carries an extra trailer, e.g. 256 KiB on 1.7B LLMs), so core
    # bases are anchored on the NNRV magic of each core's shape-0 image rather than accumulated.
    nnrv = []
    pos = data.find(NNRV_MAGIC, cmd_base)
    while pos != -1:
        nnrv.append(pos)
        pos = data.find(NNRV_MAGIC, pos + 4)
    if len(nnrv) != num_cores * num_shapes:
        raise ValueError(f"Found {len(nnrv)} NNRV images, expected {num_cores}x{num_shapes}")

    blobs = []
    for c in range(num_cores):
        core_base = nnrv[c * num_shapes]
        mem = sm.ComputeGraphs(0).MemoryAllocations(c)
        for g in range(num_shapes):
            cmd = sm.ComputeGraphs(g).Tasks(c).Commands(0)
            file_off = core_base + cmd.Offset()
            if file_off != nnrv[c * num_shapes + g]:
                raise ValueError(f"core {c} shape {g}: FlatBuffer offset 0x{file_off:x} != NNRV image at 0x{nnrv[c*num_shapes+g]:x}")
            sz = cmd.Size()
            text_off = struct.unpack_from("<I", data, file_off + 8)[0]
            start_rel = data[file_off : file_off + sz].find(START_SIG)
            blobs.append({
                "core": c,
                "shape": g,
                "core_rel_offset": cmd.Offset(),
                "file_offset": file_off,
                "size": sz,
                "text_offset": text_off,
                "start_offset_in_blob": start_rel,
                "weight_bytes": mem.WeightSize(),
                "internal_bytes": mem.InternalSize(),
                "kvcache_bytes": mem.KvcacheSize(),
                "total_ddr_bytes": mem.TotalSize(),
            })

    return {
        "file_size": len(data),
        "compiler_version": (hdr.CompilerVersion() or b"").decode("utf-8", errors="replace"),
        "toolkit_version": (hdr.ToolkitVersion() or b"").decode("utf-8", errors="replace"),
        "num_shapes": num_shapes,
        "num_cores": num_cores,
        "cmd_base": cmd_base,
        "command_size": cmd_sz,
        "weight_size": sm.WeightSize(),
        "internal_size": sm.InternalSize(),
        "kvcache_size": sm.KvcacheSize(),
        "sub_hdr_off": sub_hdr_off,
        "blobs": blobs,
    }


def analyze_firmware_isa(fw_bytes: bytes, start_rel: int) -> dict:
    """Disassemble RV32IMFV_ZICSR_ZVFH code section starting at _start and summarize ISA ops."""
    if start_rel < 0 or not OBJCOPY or not OBJDUMP:
        return {}
    # Trim trailing zero padding (.bss/.sbss gap) for fast disassembly
    code_slice = fw_bytes[start_rel:].rstrip(b"\x00")
    if len(code_slice) % 4 != 0:
        code_slice += b"\x00" * (4 - (len(code_slice) % 4))

    with tempfile.TemporaryDirectory() as td:
        bin_p = Path(td) / "fw.bin"
        elf_p = Path(td) / "fw.elf"
        bin_p.write_bytes(code_slice)
        subprocess.run(
            [
                OBJCOPY, "-I", "binary", "-O", "elf32-littleriscv",
                "--rename-section", ".data=.text,alloc,load,readonly,code,contents",
                str(bin_p), str(elf_p),
            ],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        proc = subprocess.Popen(
            [OBJDUMP, "-d", "--mattr=+m,+f,+v,+zicsr,+zvfh", str(elf_p)],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
        )
        total = 0
        nops = 0
        rvv = 0
        csr_7d0 = 0
        mmio_cna_dpu = 0
        dpu_lut_fifo = 0
        branches = 0
        loads_stores = 0
        top_mnemonics = {}

        assert proc.stdout is not None
        for line in proc.stdout:
            m = re.match(r"^\s*[0-9a-f]+:\s+[0-9a-f]+\s+([a-z0-9_.]+)\s*(.*)$", line)
            if not m:
                continue
            mnem, args = m.group(1), m.group(2)
            total += 1
            top_mnemonics[mnem] = top_mnemonics.get(mnem, 0) + 1
            if mnem == "nop":
                nops += 1
            elif mnem.startswith("v"):
                rvv += 1
            elif mnem.startswith("csr") and "0x7d0" in args:
                csr_7d0 += 1
            elif mnem in ("lw", "lh", "lhu", "lb", "lbu", "sw", "sh", "sb", "flw", "flh", "fsw", "fsh"):
                loads_stores += 1
                if "0x104(" in args:
                    dpu_lut_fifo += 1
            elif mnem == "lui" and ("0xfff01" in args or "0xfff03" in args or "0xfff04" in args or "0xfff05" in args):
                mmio_cna_dpu += 1
            elif mnem.startswith(("b", "j", "ret", "call")):
                branches += 1
        proc.wait()

    top10 = dict(sorted(top_mnemonics.items(), key=lambda kv: kv[1], reverse=True)[:12])
    return {
        "active_code_rodata_bytes": len(code_slice),
        "total_decoded_slots": total,
        "rvv_vector_insns": rvv,
        "scalar_loads_stores": loads_stores,
        "branches_jumps": branches,
        "h1_hazard_nops": nops,
        "npu_wait_csrr_0x7d0": csr_7d0,
        "mmio_engine_setup_lui": mmio_cna_dpu,
        "dpu_lut_fifo_writes": dpu_lut_fifo,
        "top_mnemonics": top10,
    }


def cmd_inspect(args):
    p = Path(args.rknn)
    data = p.read_bytes()
    info = parse_rknx(data)

    # Disassemble core 0 for each dynamic shape (and optionally all cores)
    isa_reports = []
    if not OBJCOPY or not OBJDUMP:
        print("LLVM tools unavailable. Set RKNRV_TOOLCHAIN_ROOT_PATH for ISA analysis.", file=sys.stderr)
    for b in info["blobs"]:
        if args.all_cores or b["core"] == 0:
            fw = data[b["file_offset"] : b["file_offset"] + b["size"]]
            isa = analyze_firmware_isa(fw, b["text_offset"])
            isa_reports.append({
                "shape": b["shape"],
                "core": b["core"],
                "slot_bytes": b["size"],
                "start_offset": b["start_offset_in_blob"],
                **isa,
            })
    info["isa_analysis"] = isa_reports

    print(f"=== RKNX Model: {p.name} ({info['file_size'] / (1024*1024):.2f} MiB) ===")
    print(f"  Compiler : {info['compiler_version']}")
    print(f"  Toolkit  : {info['toolkit_version']}")
    print(f"  Topology : {info['num_cores']} RKNRV (H1 rv32imfv_zicsr_zvfh) cores x {info['num_shapes']} shape(s)")
    print(f"  DDR Footprint: weights={info['weight_size']/(1024*1024):.2f} MiB, "
          f"internal={info['internal_size']/(1024*1024):.2f} MiB, "
          f"kvcache={info['kvcache_size']/(1024*1024):.2f} MiB, "
          f"fw_cmd={info['command_size']/(1024*1024):.2f} MiB")
    for rep in isa_reports:
        print(f"  [shape {rep['shape']} core {rep['core']}] slot={rep['slot_bytes']/1024:.1f} KiB, "
              f"code+rodata={rep.get('active_code_rodata_bytes', 0)/1024:.1f} KiB, "
              f"RVV={rep.get('rvv_vector_insns', 0)}, "
              f"csrr_0x7d0={rep.get('npu_wait_csrr_0x7d0', 0)}, "
              f"H1_nops={rep.get('h1_hazard_nops', 0)}")

    if args.json:
        out_j = Path(args.json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(info, indent=2))
        print(f"  [saved] {out_j}")


def cmd_extract_fw(args):
    data = Path(args.rknn).read_bytes()
    info = parse_rknx(data)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for b in info["blobs"]:
        fw = data[b["file_offset"] : b["file_offset"] + b["size"]]
        out_p = out_dir / f"shape{b['shape']}_core{b['core']}.bin"
        out_p.write_bytes(fw)
    (out_dir / "manifest.json").write_text(json.dumps(info, indent=2))
    print(f"Extracted {len(info['blobs'])} RKNRV firmware images to {out_dir}")


def cmd_patch_fw(args):
    data = bytearray(Path(args.in_rknn).read_bytes())
    info = parse_rknx(bytes(data))
    fw_dir = Path(args.fw_dir)
    patched = 0
    for b in info["blobs"]:
        cand = fw_dir / f"shape{b['shape']}_core{b['core']}.bin"
        if not cand.exists():
            cand = fw_dir / f"dyn_shape{b['shape']}/core_{b['core']}/generate_model.bin"
        if not cand.exists():
            continue
        new_fw = cand.read_bytes()
        if len(new_fw) > b["size"]:
            raise ValueError(
                f"{cand} ({len(new_fw)} B) exceeds allocated RKNX command slot ({b['size']} B) "
                f"for shape {b['shape']} core {b['core']}"
            )
        padded = new_fw + b"\x00" * (b["size"] - len(new_fw))
        data[b["file_offset"] : b["file_offset"] + b["size"]] = padded
        patched += 1

    if patched == 0:
        raise RuntimeError(f"No matching firmware binaries found in {fw_dir}")

    # Re-validate patched RKNX container before writing
    parse_rknx(bytes(data))
    out_p = Path(args.out_rknn)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_bytes(data)
    # Link companion .weight if present and output has a new stem
    in_wt = Path(args.in_rknn).with_suffix(".weight")
    out_wt = out_p.with_suffix(".weight")
    if in_wt.exists() and not out_wt.exists():
        try:
            os.link(in_wt, out_wt)
        except OSError:
            shutil.copy2(in_wt, out_wt)
    print(f"Patched {patched}/{len(info['blobs'])} RKNRV core firmware blobs -> {out_p}")


def main():
    ap = argparse.ArgumentParser(description="RKNX (.rknn) Inspector & RKNRV Firmware Patcher")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Inspect RKNX headers, DDR layout, and RKNRV ISA histogram")
    p_ins.add_argument("rknn", help="Path to .rknn file")
    p_ins.add_argument("--all-cores", action="store_true", help="Disassemble all 8 cores instead of core 0")
    p_ins.add_argument("--json", help="Save full JSON analysis report")
    p_ins.set_defaults(func=cmd_inspect)

    p_ext = sub.add_parser("extract-fw", help="Extract all (shape, core) RV32V firmware blobs from .rknn")
    p_ext.add_argument("rknn", help="Path to .rknn file")
    p_ext.add_argument("out_dir", help="Output directory")
    p_ext.set_defaults(func=cmd_extract_fw)

    p_pat = sub.add_parser("patch-fw", help="Patch recompiled RV32V firmware blobs into .rknn container")
    p_pat.add_argument("in_rknn", help="Input .rknn file")
    p_pat.add_argument("out_rknn", help="Output .rknn file")
    p_pat.add_argument("fw_dir", help="Directory containing shape{g}_core{c}.bin or build/dyn_shape{g}/core_{c}/generate_model.bin")
    p_pat.set_defaults(func=cmd_patch_fw)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
