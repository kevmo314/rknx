#!/usr/bin/env python3
"""Patch instruction words in RKNRV core firmware inside a .rknn, checking the original bytes first.

  python3 tools/fw_patch.py in.rknn out.rknn patches.json

patches.json: [{"shape": 1, "core": 7, "pc": "0x9894", "old": "0x0d...", "new": "0x0c00006f"}, ...]
pc is relative to the code start (text_offset), as printed by fw_tasks.py / fw_emu.py; words are little-endian u32.
"""
import json
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rknx_tool import parse_rknx  # noqa: E402


def main():
    src, dst, spec = sys.argv[1:4]
    data = bytearray(Path(src).read_bytes())
    blobs = {(b["shape"], b["core"]): b for b in parse_rknx(bytes(data))["blobs"]}
    patches = json.loads(Path(spec).read_text())
    for p in patches:
        b = blobs[(p["shape"], p["core"])]
        pc = int(p["pc"], 0)
        if pc < 0 or pc % 4 or pc + 4 > b["size"] - b["text_offset"]:
            sys.exit(f"pc {p['pc']} outside shape {p['shape']} core {p['core']} code ({b['size'] - b['text_offset']:#x} B)")
        off = b["file_offset"] + b["text_offset"] + pc
        cur = struct.unpack_from("<I", data, off)[0]
        if cur != int(p["old"], 0):
            sys.exit(f"mismatch at shape {p['shape']} core {p['core']} pc {p['pc']}: {cur:#010x} != {p['old']}")
        struct.pack_into("<I", data, off, int(p["new"], 0))
    Path(dst).write_bytes(data)
    print(f"{dst}: {len(patches)} words patched")


if __name__ == "__main__":
    main()
