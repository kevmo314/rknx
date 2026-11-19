#!/usr/bin/env python3
"""Symbolic trace of RKNRV core firmware: per hardware task, every MMIO register write and descriptor-block copy.

  python3 tools/fw_emu.py model.rknn --shape 1 --core 7 --start 0x7c0 --stop 0xf800 [--tasks 0-40]

Addresses (--start/--stop, task pcs) are relative to the code start (text_offset); data addresses are absolute
blob offsets. Straight-line RV32 code is evaluated with registers as (symbol, const): concrete values from lui/addi/li and image
reads, symbols for runtime slots (loads from the 0x7xxx parameter area, e.g. [0x7280] = DDR base) and anything
unknown. Branches fall through (the task code is unrolled; predicate branches only skip optional writes). A task ends
at `csrr ..., 0x7d0` (engine-done poll). Output per task: MMIO stores `addr = value` and RVV block copies
`dst <- src[n words]` with the copied words when the source is in the image.
"""
import argparse
import json
import re
import struct
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fw_tasks  # noqa: E402

REG = re.compile(r"(-?0x[0-9a-f]+|-?\d+)?\((\w+)\)")


class V(tuple):
    """(sym, const): sym None = concrete."""
    def __new__(cls, sym, c):
        return super().__new__(cls, (sym, c & 0xFFFFFFFF))

    def __add__(self, k):
        return V(self[0], self[1] + k)

    def __str__(self):
        s, c = self
        if s is None:
            return hex(c)
        return s if c == 0 else f"{s}{'+' if c < 0x80000000 else '-'}{hex(c if c < 0x80000000 else (1 << 32) - c)}"


def num(t):
    return int(t, 0)


def trace(ins, img, text_off, start, stop, want):
    r = {"zero": V(None, 0)}
    mem, tasks, cur, vl, vregs = {}, [], [], 0, {}
    get = lambda n: r.get(n, V(f"?{n}", 0))

    def load(addr):
        if addr in mem:
            return mem[addr]
        if addr[0] is None and 0x7000 <= addr[1] < text_off:   # runtime parameter area (DDR bases, Th/Tc/Ts)
            return V(f"[{hex(addr[1])}]", 0)
        if addr[0] is None and addr[1] + 4 <= len(img):
            return V(None, struct.unpack_from("<I", img, addr[1])[0])
        return V(f"[{addr}]", 0)

    for pc, op, a in ins:
        if pc < start:
            continue
        if pc >= stop:
            break
        o = [x.strip() for x in a.split(",")] if a else []
        if op == "csrr" and "0x7d0" in a:
            tasks.append((pc, cur))
            cur = []
            r[o[0]] = V("busy", 0)
            continue
        try:
            if op == "lui":
                r[o[0]] = V(None, num(o[1]) << 12)
            elif op == "auipc":
                r[o[0]] = V(None, pc + text_off + (num(o[1]) << 12))
            elif op == "li":
                r[o[0]] = V(None, num(o[1]))
            elif op == "mv":
                r[o[0]] = get(o[1])
            elif op == "addi":
                r[o[0]] = get(o[1]) + num(o[2])
            elif op in ("add", "sub"):
                x, y = get(o[1]), get(o[2])
                if op == "sub":
                    r[o[0]] = V(x[0], x[1] - y[1]) if y[0] is None else V(f"({x}-{y})", 0)
                elif x[0] is None:
                    r[o[0]] = V(y[0], x[1] + y[1])
                elif y[0] is None:
                    r[o[0]] = V(x[0], x[1] + y[1])
                else:
                    r[o[0]] = V(f"({x}+{y})", 0)
            elif op in ("slli", "srli", "srai", "andi", "ori", "xori", "mul", "and", "or", "xor", "sll", "srl"):
                x = get(o[1])
                y = V(None, num(o[2])) if op.endswith("i") else get(o[2])
                if x[0] is None and y[0] is None:
                    f = {"slli": lambda p, q: p << q, "sll": lambda p, q: p << q, "srli": lambda p, q: p >> q,
                         "srl": lambda p, q: p >> q, "srai": lambda p, q: (p - (1 << 32) if p >> 31 else p) >> q,
                         "andi": lambda p, q: p & q, "and": lambda p, q: p & q, "ori": lambda p, q: p | q,
                         "or": lambda p, q: p | q, "xori": lambda p, q: p ^ q, "xor": lambda p, q: p ^ q,
                         "mul": lambda p, q: p * q}[op]
                    r[o[0]] = V(None, f(x[1], y[1] & 0xFFFFFFFF if not op.endswith("i") else y[1]))
                else:
                    r[o[0]] = V(f"{op}({x},{y})", 0)
            elif op == "lw":
                off, base = REG.match(o[1]).groups()
                r[o[0]] = load(get(base) + num(off or "0"))
            elif op == "sw":
                off, base = REG.match(o[1]).groups()
                addr = get(base) + num(off or "0")
                if addr[0] is None and addr[1] >= 0xFFF00000:
                    cur.append(("w", addr[1], get(o[0])))
                else:
                    mem[addr] = get(o[0])
            elif op == "vsetivli":
                vl = num(o[1])
            elif op == "vsetvli":
                v = get(o[1])
                vl = v[1] if v[0] is None else -1
            elif op == "vle32.v":
                src = get(REG.match(o[1]).group(2))
                words = None
                if src[0] is None and vl > 0 and src[1] + 4 * vl <= len(img):
                    words = list(struct.unpack_from(f"<{vl}I", img, src[1]))
                vregs[o[0]] = (src, vl, words)
            elif op == "vse32.v":
                dst = get(REG.match(o[1]).group(2))
                src, n, words = vregs.get(o[0], (V("?", 0), vl, None))
                cur.append(("v", dst, src, n, words))
            elif op in ("jal", "jalr"):
                cur.append(("call", a.split("<")[0].strip()))
            elif o and re.fullmatch(r"[a-z]+\d*|ra|sp|gp|tp", o[0]) and not op.startswith(("b", "s", "c", "v", "f")):
                r[o[0]] = V(f"{op}?", 0)
        except (AttributeError, ValueError, IndexError):
            pass
    lo, hi = want
    for i, (pc, ev) in enumerate(tasks):
        if not lo <= i <= hi:
            continue
        print(f"task {i} (ends @{pc:x})")
        for e in ev:
            if e[0] == "w":
                print(f"   W {e[1]:08x} = {e[2]}")
            elif e[0] == "v":
                _, dst, src, n, words = e
                w = " ".join(f"{x:08x}" for x in words) if words else ""
                print(f"   V {dst} <- {src} [{n}w] {w}")
            else:
                print(f"   CALL {e[1]}")
    return tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rknn", type=Path)
    ap.add_argument("--shape", type=int, default=1)
    ap.add_argument("--core", type=int, default=7)
    ap.add_argument("--start", type=lambda s: int(s, 0), required=True, help="function entry to evaluate from")
    ap.add_argument("--stop", type=lambda s: int(s, 0), required=True)
    ap.add_argument("--tasks", default="0-100000", help="task index range to print, e.g. 96-140")
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.tasks.split("-"))
    with tempfile.TemporaryDirectory() as td:
        ins = fw_tasks.disasm(a.rknn, a.shape, a.core, Path(td))
        blob = next(b for b in json.loads((Path(td) / "manifest.json").read_text())["blobs"]
                    if b["shape"] == a.shape and b["core"] == a.core)
        img = (Path(td) / f"shape{a.shape}_core{a.core}.bin").read_bytes()   # image loads at 0; code at text_offset
    trace(ins, img, blob["text_offset"], a.start, a.stop, (lo, hi))


if __name__ == "__main__":
    main()
