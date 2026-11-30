/*
 * Top-k over FP16 on RKNRV cores (rv32imfv_zicsr_zvfh, -mcpu=H1): see topk_f16.c.
 *
 * Values are FP16 bit patterns (no NaNs; -0 counts as +0). 1 <= k <= n (clamped), n < 32768.
 */
#ifndef RKNRV_TOPK_F16_H
#define RKNRV_TOPK_F16_H

#include <stdint.h>

/* FP16 bits of the k-th largest of x[0..n), counted with repeats (zero as +0). */
uint16_t rknrv_topk_kth_f16(const uint16_t *x, int n, int k);

/* The first index i maximizing score[i] among the i with rank[i] >= the k-th largest rank (ties at the threshold
 * kept). With score = rank / T + Gumbel noise this samples from the top k at temperature T. */
int32_t rknrv_topk_argmax_f16(const uint16_t *rank, const uint16_t *score, int n, int k);

#endif
