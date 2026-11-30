// Xenithium · private: the IQ kernels' variants for the pool's fast schedule (moe_cpu.cpp, XEN_MOE_CPU_FAST=1).
// Same sums as moe_cpu_iq_gate_up / moe_cpu_iq_down (same bits); they add prefetch only: across the tiles of one job
// (the next tile's first rows, the up rows' start during the gate rows), and a lead-in of a job the thread takes next.
#pragma once

#include "xenithium/kernels/moe/moe_cpu.hpp"

namespace xenithium::kernels {

void moe_cpu_iq_gate_up_pf(MoeCpuIsa isa, const IqBlobLayout &l, const IqExpertView &v, float act_clamp, const uint16_t *x, int ldx, uint32_t mask,
                           int t0, int t1, uint16_t *h);
void moe_cpu_iq_down_pf(MoeCpuIsa isa, const IqBlobLayout &l, const IqExpertView &v, const uint16_t *h, uint32_t mask, int t0, int t1, float *y,
                        int ldy);
// Prefetch into L2 about `bytes` of each stream from tile t0 on: gate and up rows (down false) or down rows.
void moe_cpu_iq_lead_in(const IqBlobLayout &l, const IqExpertView &v, bool down, int t0, int bytes);

}  // namespace xenithium::kernels
