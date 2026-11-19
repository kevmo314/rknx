#!/usr/bin/env python3
"""Instrument core 0's decrypted decode firmware: where do the cycles go?

  python3 tools/prof_wfn.py <plain>/src/dyn_shape<S>/core_0           # counters (core 0 only)
  python3 tools/prof_wfn.py <plain>/src/dyn_shape<S>/core_<C> --outline-only   # any core

Both modes move the soft_wfn() poll loop (wait for the previous engine task, then ack), inlined at every submit, into
one out-of-line copy. --outline-only stops there (smaller code, logits intact). Otherwise that copy times the poll
(CSR 0xc00; counters enabled with mcounteren 0x306 = 7 as the profile builds do), every rknrv_rccl_* call is timed
through a wrapper generated from its own declaration, and main() writes eight u32 over the start of output 0:
{total cycles, engine-wait cycles, wfn calls, instructions retired, RCCL cycles, reduce, broadcast, other RCCL}.
Read them from the raw first 32 bytes of output 0 (the logits are overwritten in timing builds).
Counters are reported through g_output_addr_0, which only core 0 has (workers would write into their own local bank).
"""
import re
import sys
from pathlib import Path

WFN = re.compile(r"static inline void soft_wfn\(void\)\n\{(.*?)\n\}\n", re.S)
DECL = re.compile(r"(?m)^int (rknrv_rccl_\w+)\(([^;]*)\);")
MAIN = "\nint __attribute__((section(\".text.main\"))) main() {\n"


def wrapper(fn, params, idx):
    names = ", ".join(re.search(r"(\w+)\s*(\[\d*\])?\s*$", p)[1] for p in params.split(","))
    return (f"int prof_{fn}({params}) {{ uint32_t t0 = prof_cycles(); int r = {fn}({names}); "
            f"uint32_t dt = prof_cycles() - t0; g_prof[4] += dt; g_prof[{idx}] += dt; return r; }}\n")


def main():
    d, outline_only = Path(sys.argv[1]), "--outline-only" in sys.argv
    gm = (d / "generate_model.c").read_text()
    body = WFN.search(gm)[1]
    rccl = DECL.findall(gm)
    for f in sorted(d.glob("*.c")):
        s = f.read_text()
        if "static inline void soft_wfn(void)" not in s:
            continue
        stub = "void prof_soft_wfn(void);\nstatic inline void soft_wfn(void) { prof_soft_wfn(); }\n"
        if not outline_only:
            stub += "".join(f"int prof_{fn}({params});\n" for fn, params in rccl)
            for fn, _ in rccl:  # calls (indented), not the column-0 declarations
                s = re.sub(rf"(?m)^(\s+){fn}\(", rf"\1prof_{fn}(", s)
        s = WFN.sub(lambda _: stub, s, count=1)
        if f.name == "generate_model.c":
            if outline_only:
                impl = f"void __attribute__((noinline)) prof_soft_wfn(void)\n{{{body}\n}}\n"
                s = s.replace(MAIN, "\n" + impl + MAIN, 1)
            else:
                assert "g_output_addr_0 =" in s, "counters are reported through output 0: core 0 only"
                idx = {"rknrv_rccl_reduce": 5, "rknrv_rccl_broadcast": 6}
                impl = ("uint32_t g_prof[8];\n"
                        "static inline uint32_t prof_cycles(void) { uint32_t t; asm volatile(\"csrr %0, 0xc00\" : \"=r\"(t) : : \"memory\"); return t; }\n"
                        "static inline uint32_t prof_instret(void) { uint32_t t; asm volatile(\"csrr %0, 0xc02\" : \"=r\"(t) : : \"memory\"); return t; }\n"
                        f"void __attribute__((noinline)) prof_soft_wfn(void)\n{{\n  uint32_t t0 = prof_cycles();\n{{{body}\n}}\n"
                        "  g_prof[1] += prof_cycles() - t0;\n  g_prof[2]++;\n}\n"
                        + "".join(wrapper(fn, params, idx.get(fn, 7)) for fn, params in rccl))
                head = ("  asm volatile(\"csrw 0x306, %0\" :: \"rK\"(0x7));\n"
                        "  for (int i = 0; i < 8; i++) g_prof[i] = 0;\n"
                        "  uint32_t prof_t0 = prof_cycles(), prof_i0 = prof_instret();\n")
                s = s.replace(MAIN, "\n" + impl + MAIN + head, 1)
                tail = ("  g_prof[0] = prof_cycles() - prof_t0;\n  g_prof[3] = prof_instret() - prof_i0;\n"
                        "  for (int i = 0; i < 8; i++) rknrv_write_local_dram_asm(g_output_addr_0 + 4 * i, g_prof[i]);\n")
                k = s.rfind(" return 0;\n}")
                s = s[:k] + tail + s[k:]
        f.write_text(s)
        print(f"instrumented {f.name}")


if __name__ == "__main__":
    main()
