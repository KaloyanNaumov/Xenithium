#include "moe.hpp"

#include <stdexcept>
#include <string>

namespace xenithium::arch::glm53 {

namespace k = xenithium::kernels;

MoeSet MoeSet::from(const load::DenseStore &dense, const Config &cfg, int cards) {
  MoeSet m;
  const MoeDims d = cfg.moe_dims();
  m.shape = k::MoeShape{d.hidden, d.inter, d.experts, d.topk, d.shared_inter, cards, 0};
  m.shape.tp = true;
  m.shape.rows_cap = k::kStepRows32;
  m.shape.route = k::MoeRouteMode::sigmoid_norm;
  m.shape.route_scale = d.route_scale;
  m.shape.route_floor = d.route_floor;
  m.shape.route_bias = d.route_bias;
  m.shape.shared_gate = d.shared_gate;
  m.shape.act_clamp = d.act_clamp;
  m.shape.iq = true;
  m.w.resize(static_cast<size_t>(cards));
  for (int c = 0; c < cards; ++c)
    for (int s = 0; s < cfg.moe_layers(); ++s) {
      const int l = cfg.dense_layers + s;
      k::MoeWeights w;
      w.router = dense.at(c, block_name(l, "ffn_gate_inp.weight")).dense();
      const auto &bias = dense.at(c, block_name(l, "exp_probs_b.bias"));
      w.route_bias = reinterpret_cast<const float *>(bias.ptr);
      w.shared_gu = dense.at(c, block_name(l, "ffn_gate_shexp.weight")).dense();
      w.shared_down = dense.at(c, block_name(l, "ffn_down_shexp.weight")).dense();
      // The trunk's plan splits the shared expert's inner columns over the cards; the MTP sidecar's keeps all on each card.
      if (c == 0 && s == 0) m.shape.shared_split = w.shared_down.k != d.shared_inter;
      if (w.router.n != d.experts || w.router.kind != k::DenseKind::bf16 || bias.bytes != static_cast<size_t>(d.experts) * 4 ||
          w.shared_gu.n != 2 * m.shape.shared_w() || w.shared_down.n != d.hidden || w.shared_down.k != m.shape.shared_w())
        throw std::runtime_error("glm53 moe: unexpected shapes for layer " + std::to_string(l) +
                                 " (want a bf16 router of exactly `experts` rows, exp_probs_b fp32, shared gate | up and down with all or 1/cards "
                                 "of the inner columns)");
      m.w[static_cast<size_t>(c)].push_back(w);
    }
  return m;
}

}  // namespace xenithium::arch::glm53
