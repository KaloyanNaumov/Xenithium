// Xenithium · the decode W4A8 MoE's h scale group and its shape rules, as plain integer code (no SYCL): the kernels
// (moe.cpp gate_up8g / down / rot_quant_h, moe_decode's refusals, moe_hs_elems) and the host gate moe-a8-group-host call
// the same functions.
//
// The tp blob's down codes come in k pieces (moe_layout): 64-k half blocks while a card's inter columns are a multiple of
// 64 (one card, TP2's 320), 32-k quarter blocks otherwise (TP4's 640 / 4 = 160). Decode W4A8 quantises h to int8 with one
// scale per group of columns, and that group is the piece: down's s8 x s4 call reads one piece's weights against one
// scale. So a card with 160 columns has 5 groups of 32.
#pragma once

namespace xenithium::kernels {

// The down codes' k piece: 64-k half blocks while inter_c is a multiple of 64 (TP1 / TP2), 32-k quarter blocks
// otherwise (TP4's 640 / 4 = 160 columns per card).
inline constexpr int moe_tp_piece(int inter_c) { return inter_c % 64 == 0 ? 64 : 32; }

// Decode W4A8 (MoeShape:a8) shape rules, the ones moe_decode refuses by. h's scale group is the piece: any inter_c of 32
// columns has one; a step above 32 rows has no a8 form (the 64-row shape's scratch is numbered by (row, rank), which the
// a8 h and scale layout is not); the Hadamard rotation is a 64-column block, so rot needs the 64-column group.
inline constexpr bool moe_a8_inter_ok(int inter_c) { return inter_c > 0 && inter_c % 32 == 0; }
inline constexpr bool moe_a8_rows_ok(int rows) { return rows >= 1 && rows <= 32; }
inline constexpr bool moe_a8_rot_ok(int inter_c) { return moe_tp_piece(inter_c) == 64; }
// h scale groups per (slot row) on a card: the length of one row of MoeScratch::hs.
inline constexpr int moe_a8_groups(int inter_c) { return inter_c / moe_tp_piece(inter_c) > 1 ? inter_c / moe_tp_piece(inter_c) : 1; }

}  // namespace xenithium::kernels
