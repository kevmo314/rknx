# `RKNRV` (`rv32imfv_zicsr_zvfh`, `-mcpu=H1`) core architecture

Disassembling extracted core firmware blobs via `rknx_tool.py` (`llvm-objdump --mattr=+m,+f,+v,+zicsr,+zvfh`) and inspecting the underlying `rknrv` toolchain (`clang-20` targeting `riscv32` `-mcpu=H1`) showed how the observed H1 firmware executes neural networks.

1. **Per-Core RISC-V Vector Processor (`H1`)**:
   - Each NPU core in the reference device runs a dedicated 32-bit RISC-V processor implementing `RV32IMFV` + `Zicsr` + `Zvfh` (half-precision FP16 vector arithmetic with `m8` register grouping: `vle16.v`, `vse16.v`, `vfadd.vv`, `vfmul.vf`, `vfredusum.vs`, `vfncvt.f.f.w`, etc.).
   - Entry signature (`boot/startup.nrvS`): `lui t0, 0xfff02; addi t0, t0, 0x400; lui t1, 0x3c; addi t1, t1, -0x55c` (`b722f0ff 93820240 37c30300 130343aa`).
   - Pipeline hazard scheduling: `-mcpu=H1` lacks hardware scoreboarding on certain multi-cycle vector/MMIO paths and relies on compiler-inserted `nop` slots (`h1_hazard_nops`).
2. **Memory-Mapped Hardware Accelerators & Custom CSRs**:
   - `0xfff01000`: **CNA (Convolution / Matrix-Multiply Array)** — W4A16 / W8A16 / FP16 block MAC engine configured via scalar `sw` sequences from the H1 core.
   - `0xfff02400`: **Core Boot / Doorbell / Interrupt Control**.
   - `0xfff03000`: **DPU (Data Processing Unit)** — hardware post-processing & non-linear LUT engine (`0xfff03104` LUT FIFO).
   - `0xfff04000 .. 0xfff05000`: **NPU Page / Tensor DMA Engines** moving tiles between shared 5 GiB LPDDR4X and per-core local SRAM.
   - **`CSR 0x7d0` (`csrr rd, 0x7d0`)**: Custom hardware completion barrier register polled between asynchronous CNA/DPU/DMA tile launches (`3,111` barriers in `talker` shape 0; `537` barriers in `encoder_b6_q8`).
   - **`RCCL` (`librccl_lib_P1.a`)**: Hardware-assisted 8-core tensor-parallel all-reduce / broadcast primitives executed across the 8 H1 cores at every Transformer attention `o_proj` and MLP `down_proj` layer.

## Compiler driver wrapper

Inspecting `rknn3-toolkit`'s code generator revealed that its emitted `Makefile` hardcodes `CFLAGS += -Os -g` and `LDFLAGS += -Os -g` in **both** debug and release builds — bloating intermediate object files 10x with DWARF debug info (immediately discarded by `llvm-objcopy -S -O binary`) and forcing `-Os` size optimization on hot MMIO register setup, page-offset arithmetic, and RVV epilogue loops.

The [compiler wrapper](../tools/rknrv_cc_wrapper.c) supports two optimization modes.
- **`RKNRV_OPT_MODE=ref`**: Strips only `-g` and `-fstack-usage`, producing **bit-for-bit identical `-Os` `.text`/`.rodata` firmware** as unmodified `rknn3-toolkit` in the reference comparison while reducing compilation time.
- **`RKNRV_OPT_MODE=turbo`**: Replaces `-Os -g` with **`-O3`** and preserves `-mcpu=H1`, `-fno-vectorize`, and `-fno-slp-vectorize`. These flags retain H1 hazard scheduling and explicit RVV intrinsics while `clang-20` performs aggressive constant propagation, CSE across 8-core MMIO descriptor writes, and branch layout optimization (`RKNRV_EXTRA_OBJ` also supports linking custom RV32V `.o` kernel overrides ahead of `-lkernel_lib_P1` / `-lrccl_lib_P1`).
- **Measured Static Firmware Impact**:
  - `1.7B encoder_b6_q8` (`shape 0 core 0`): `code+rodata` shrinks `517.8 KiB -> 496.6 KiB`, `H1_nops` drops `14.1%` (`19,098 -> 16,396`), hardware latency improves `25.621 ms -> 25.597 ms`.
  - `speech_decoder_w4_q8` (`shape 0 core 0`): `H1_nops` drops `16.4%` (`18,645 -> 15,586`), hardware latency improves `29.196 ms -> 29.123 ms`.
  - Because `88–95%` of NPU cycles on static graphs are spent inside asynchronous `CSR 0x7d0` CNA MAC tiles, scalar/RVV firmware `-O3` produced a small latency improvement in these tests while graph-level quantization, shape specialization, vocabulary pruning, and streaming overlap deliver multiplicative end-to-end speedups.
