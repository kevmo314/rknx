# Profiling H1 firmware

The reference measurements used a pruned 1.7B LLM over USB at a 1000 MHz NPU clock. See
[prof_wfn.py](../tools/prof_wfn.py) for instrumentation of the observed generated firmware.

## Decode cycle breakdown on core 0

Counters (CSR `0xc00`/`0xc02`, enabled with `mcounteren`=7 as the profile builds do) were written
to the start of the logits on each decode step. The current helper writes eight 32-bit counters to the first 32 bytes of output 0.

| | cycles | share |
|---|---:|---:|
| total | 6.0 M | 100% (~6.5 ms; the RISC-V core runs at ~0.9-1 GHz) |
| waiting for engine tasks (`soft_wfn`, 1,777 tasks) | 1.35 M | 22% |
| RCCL reduce/broadcast/barrier (incl. waiting for other cores) | 1.73 M | 29% |
| programming tasks (descriptor copies, MMIO address writes) + control code | 2.92 M | 49% (~1,640 cycles/task) |

Instructions retired: 1.59 M (IPC ~0.27). Decode is bound by firmware execution, not by the NPU engines: the engines
are busy ~22% of the time. `-O2` instead of `-Os` changes nothing (+0.6% cycles, more code). A separate experiment
(all 8 cores, removing 28 post-attention copy tasks) measured ~2.3 us per task end to end.

## Microbenchmarks on an H1 core (decode firmware of core 0, cycles)

| operation | cost |
|---|---:|
| descriptor commit, 32 words to an engine register block (vector store) | ~33 cycles |
| single engine register write | ~22 cycles |
| straight-line code fetched from DRAM (16 KB of nops) | 2.76 cycles/instruction |
| the same in a 1 KB loop (I-cache) | 1.14 cycles/instruction |
| CPU clock 1000 -> 1310 MHz (`rknn-smi set -t cpu_freq`) | decode 6.21 -> 6.16 ms: the H1 cores run on the NPU clock |
| poll loop moved out of line on all 8 cores (-7.5% code) | decode 6.22 -> 6.16 ms, logits bit-exact |

Register programming is cheap (~260 cycles/task); the per-task CPU cost is code fetch of the fully unrolled firmware
and, mostly, the attention bookkeeping: on core 7 only 645 of the per-token submits are simple parameterless ones; the
rest are attention submits carrying scalar control code (KV group/residual arithmetic from Th/Tc) that is recomputed
in every layer although Th/Tc are the same for all 28 layers. Next: hoist that control out of the per-layer code and
drive simple submits from a compact table + cached interpreter.

## Critical path (follow-up, same setup)

- Core 0 is the decode critical path: workers have ~50% slack at layer boundaries (+20k cycles per layer call on
  workers costs +0.11 ms, on core 0 +0.20 ms). Core 0 per token: engine wait 22%, RCCL reduce (56 x ~17.8k cycles)
  16%, broadcast (~9.2k) 8.5%, other RCCL 5%, task programming/control ~48%. Reduce/broadcast are DDMA task sequences
  with internal barriers, not CPU loops.
- Per call excluding engine waits: simple submits ~1,250 cycles, attention-control submits ~720. Register writes cost
  3-4x more while the engine runs (commit 148 vs 33 cycles idle, address write 88 vs 22): that is the per-task floor.
- Skipping descriptor commits the ping-pong bank already holds is not a lever: in the straight-line decode submit
  sequences only 1 of 2,855 (core 0) and 0 of 1,823 (core 7) commits repeat the block committed two tasks earlier.
- Remaining structural lever: shorten core 0's serial reduce -> RMSNorm -> broadcast chain (all-reduce on every core
  removes the broadcast and its barrier, ~10 us per half-layer, est. <= ~9% of decode).
