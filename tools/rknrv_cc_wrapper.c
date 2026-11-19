/*
 * RKNRV (rv32imfv_zicsr_zvfh, -mcpu=H1) Compiler Driver Wrapper.
 *
 * Rockchip's rknn3-toolkit generates a Makefile that hardcodes:
 *   CFLAGS  += -Os -g
 *   LDFLAGS += -Os -g
 * in BOTH debug and release branches, wasting 10x disk/CPU on DWARF debug info
 * (immediately stripped by `llvm-objcopy -S -O binary`) and forcing `-Os` size
 * optimization on hot per-layer NPU MMIO/RCCL dispatch code across all 8 H1 cores.
 *
 * Modes (controlled by env var `RKNRV_OPT_MODE`):
 *   - "ref" (default): Strips ONLY `-g` / `-fstack-usage`. Produces bit-identical
 *     `-Os` `.text`/`.rodata` machine code as unmodified clang-20 for 100% fair
 *     Rockchip SDK reference baselines, while cutting compile time & `.o` size.
 *   - "turbo": Replaces `-Os -g` with `-O3` (retaining `-mcpu=H1` and
 *     `-fno-vectorize` / `-fno-slp-vectorize` so H1's pipeline hazard `nop`
 *     insertion and explicit RVV `m8` intrinsics remain 100% hardware-safe while
 *     clang-20 aggressively optimizes register allocation, CSE across 8-core page
 *     address calculations, constant propagation, and branch layout).
 *     Optionally injects custom RV32V object overrides via `RKNRV_EXTRA_OBJ`.
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <libgen.h>
#include <limits.h>

int main(int argc, char **argv) {
    char self_path[PATH_MAX];
    ssize_t n = readlink("/proc/self/exe", self_path, sizeof(self_path) - 1);
    if (n < 0) {
        perror("readlink /proc/self/exe");
        return 127;
    }
    self_path[n] = '\0';

    char dir_buf[PATH_MAX];
    strncpy(dir_buf, self_path, sizeof(dir_buf) - 1);
    dir_buf[sizeof(dir_buf) - 1] = '\0';
    char *bin_dir = dirname(dir_buf);

    char real_clang[PATH_MAX];
    snprintf(real_clang, sizeof(real_clang), "%s/clang-20", bin_dir);

    const char *mode = getenv("RKNRV_OPT_MODE");
    int is_turbo = (mode != NULL && strcmp(mode, "turbo") == 0);
    int is_raw   = (mode != NULL && strcmp(mode, "raw") == 0);

    if (is_raw) {
        argv[0] = real_clang;
        execv(real_clang, argv);
        perror("execv clang-20");
        return 127;
    }

    const char *extra_obj = is_turbo ? getenv("RKNRV_EXTRA_OBJ") : NULL;
    int is_link_step = 1;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-c") == 0 || strcmp(argv[i], "-E") == 0 || strcmp(argv[i], "-S") == 0) {
            is_link_step = 0;
            break;
        }
    }

    char **new_argv = calloc((size_t)argc + 16, sizeof(char *));
    if (!new_argv) return 127;

    int out_i = 0;
    new_argv[out_i++] = real_clang;

    int injected_opt = 0;
    int injected_extra = 0;

    for (int i = 1; i < argc; i++) {
        const char *arg = argv[i];

        /* Strip DWARF debug info (-g) and unused .su stack usage dump in both ref & turbo */
        if (strcmp(arg, "-g") == 0 || strcmp(arg, "-fstack-usage") == 0) {
            continue;
        }

        if (is_turbo && strcmp(arg, "-Os") == 0) {
            if (!injected_opt) {
                new_argv[out_i++] = "-O3";
                injected_opt = 1;
            }
            continue;
        }

        /* Before linking -lkernel_lib_P1 / -lrccl_lib_P1, allow custom RV32V .o override */
        if (is_turbo && is_link_step && extra_obj && extra_obj[0] != '\0' && !injected_extra) {
            if (strncmp(arg, "-lkernel_lib_", 13) == 0 || strncmp(arg, "-lrccl_lib_", 11) == 0) {
                new_argv[out_i++] = (char *)extra_obj;
                injected_extra = 1;
            }
        }

        new_argv[out_i++] = (char *)arg;
    }

    new_argv[out_i] = NULL;
    execv(real_clang, new_argv);
    perror("execv clang-20");
    return 127;
}
