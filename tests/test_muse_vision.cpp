// Host gate for the Muse vision tower: exact config.json parse and the preprocessing tables (resize,
// grid embedding, window permutation, I/J rope, 2x2 merge). No SYCL; goldens were computed with
// python3 -I (stdlib math + struct float32 rounding) in an independent reference script.
#include <unistd.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>
#include <vector>

#include "xenithium/arch/muse_glimmer/arch.hpp"
#include "xenithium/arch/muse_glimmer/vision.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/model/arch.hpp"
#include "xenithium/model/checkpoint.hpp"

namespace fs = std::filesystem;
namespace mg = xenithium::arch::muse_glimmer;
namespace m = xenithium::model;

namespace {
int g_fail = 0;

void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_fail;
}

void eq_i(int got, int want, const std::string &what) {
  expect(got == want, what + " (got " + std::to_string(got) + ", want " + std::to_string(want) + ")");
}

void eq_d(double got, double want, const std::string &what) {
  expect(got == want, what + " (got " + std::to_string(got) + ", want " + std::to_string(want) + ")");
}

void eq_f(float got, float want, const std::string &what) {
  expect(got == want, what + " (got " + std::to_string(got) + ", want " + std::to_string(want) + ")");
}

template <class T>
void eq_vec(const std::vector<T> &got, const std::vector<T> &want, const std::string &what) {
  bool ok = got.size() == want.size();
  if (ok)
    for (size_t i = 0; i < got.size(); ++i)
      if (got[i] != want[i]) { ok = false; break; }
  expect(ok, what);
  if (!ok) {
    std::printf("  got :");
    for (T v : got) std::printf(" %d", static_cast<int>(v));
    std::printf("\n  want:");
    for (T v : want) std::printf(" %d", static_cast<int>(v));
    std::printf("\n");
  }
}

std::string fixture() {
  std::ifstream f("tests/data/muse-glimmer-1.5-30B-config.json");
  if (!f) throw std::runtime_error("missing tests/data/muse-glimmer-1.5-30B-config.json");
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

struct Dir {
  fs::path path;
  Dir() : path(fs::temp_directory_path() / ("xenithium-test-muse-vision-" + std::to_string(::getpid()))) {
    fs::create_directories(path);
  }
  ~Dir() { fs::remove_all(path); }
  void write(const std::string &json) {
    std::ofstream f(path / "config.json");
    f << json;
  }
  m::ModelConfig load() const { return m::ModelConfig::load(path.string()); }
};

using TapPair = std::array<mg::MuseTap, 2>;
TapPair tap(int lo, float wl, int hi, float wh) { return {mg::MuseTap{lo, wl}, mg::MuseTap{hi, wh}}; }
}  // namespace

int main() {
  try {
    // ---- the exact Muse vision config ---------------------------------------------------------------
    Dir d;
    d.write(fixture());
    const auto c = mg::Config::parse(d.load());
    const auto &v = c.vision;
    eq_i(v.layers, 50, "vision layers 50");
    eq_i(v.hidden, 1536, "vision hidden 1536");
    eq_i(v.heads, 16, "vision heads 16");
    eq_i(v.inter, 8960, "vision inter 8960");
    eq_i(v.patch, 14, "patch 14");
    eq_i(v.temporal, 2, "patch_temporal 2");
    eq_i(v.merge, 2, "merge 2");
    eq_i(v.pos_height, 32, "pos_emb_height 32");
    eq_i(v.pos_width, 32, "pos_emb_width 32");
    eq_d(v.layer_norm_eps, 1e-5, "layer_norm_eps 1e-5");
    expect(v.hidden_act == "gelu", "hidden_act gelu");
    eq_d(v.rope_theta, 10000.0, "vision rope theta 10000");
    expect(v.use_ij_pos_encoding, "use_ij_pos_encoding true");
    eq_i(v.video_compression_ratio, 4, "video_compression_ratio 4");
    eq_i(v.head_dim(), 96, "vision head_dim 96");
    eq_i(v.merged_dim(), 6144, "merged dim 6144");
    eq_i(v.out_hidden, 6144, "out_hidden_size 6144");
    eq_i(v.projector_hidden, 4096, "projector_hidden_size 4096");
    eq_i(v.image_token, 200092, "image_token_id 200092");
    eq_i(v.video_token, 200091, "video_token_id 200091");
    eq_i(static_cast<int>(v.full.size()), 50, "50 per-layer vision flags");
    int full = 0;
    for (int l = 0; l < 50; ++l) {
      const bool want = (l >= 3 && l <= 47 && (l - 3) % 4 == 0) || l == 49;
      expect(v.full[static_cast<size_t>(l)] == want, "vision layer " + std::to_string(l) + (want ? " full" : " window"));
      full += v.full[static_cast<size_t>(l)] ? 1 : 0;
    }
    eq_i(full, 13, "13 full vision layers");

    // ---- muse_smart_resize --------------------------------------------------------------------------
    struct ResizeCase { int h, w, oh, ow; };
    const std::vector<ResizeCase> resizes = {
        {224, 224, 224, 224}, {448, 896, 448, 896}, {1080, 1920, 1092, 1932},
        {2048, 2048, 1792, 1792}, {2160, 3840, 1344, 2380}, {1000, 3000, 1008, 2996},
        {28, 56, 28, 56}, {28, 120000, 28, 114688}, {120000, 28, 114688, 28}};
    for (const auto &r : resizes) {
      mg::MuseGrid g;
      std::string err;
      const bool ok = mg::muse_smart_resize(r.h, r.w, g, err, v.patch, v.merge);
      expect(ok && g.height == r.oh && g.width == r.ow,
             "resize " + std::to_string(r.h) + "x" + std::to_string(r.w) + " -> " +
                 std::to_string(r.oh) + "x" + std::to_string(r.ow) + " (got " +
                 std::to_string(g.height) + "x" + std::to_string(g.width) + ")");
      expect(g.height % 28 == 0 && g.width % 28 == 0,
             "resize " + std::to_string(r.h) + " multiples of 28");
      expect(static_cast<int64_t>(g.height / 28) * (g.width / 28) <= mg::kMuseMaxMergedTokens,
             "resize " + std::to_string(r.h) + " within 4096 merged tokens");
    }
    for (const auto &[h, w] : std::vector<std::pair<int, int>>{{1024, 1024}, {1080, 1920}, {4000, 300}, {28, 120000}}) {  // a server's lower cap
      mg::MuseGrid g;
      std::string err;
      const bool ok = mg::muse_smart_resize(h, w, g, err, v.patch, v.merge, 1337);
      expect(ok && g.height >= 28 && g.width >= 28 && g.height % 28 == 0 && g.width % 28 == 0 && (g.height / 28) * (g.width / 28) <= 1337,
             "resize " + std::to_string(h) + "x" + std::to_string(w) + " under a cap of 1,337 tokens -> " + std::to_string(g.height) + "x" + std::to_string(g.width));
    }
    {
      mg::MuseGrid g;
      std::string err;
      expect(!mg::muse_smart_resize(0, 10, g, err) && err.find("empty") != std::string::npos,
             "resize refuses an empty image");
    }

    // ---- muse_grid_axis: exact bilinear taps -------------------------------------------------------
    const std::vector<std::vector<TapPair>> small = {
        {tap(15, 0.5f, 16, 0.5f)},
        {tap(7, 0.5f, 8, 0.5f), tap(23, 0.5f, 24, 0.5f)},
        {tap(2, 0.30000001192092896f, 3, 0.699999988079071f),
         tap(9, 0.8999999761581421f, 10, 0.10000000149011612f),
         tap(15, 0.5f, 16, 0.5f),
         tap(21, 0.10000000149011612f, 22, 0.8999999761581421f),
         tap(28, 0.699999988079071f, 29, 0.30000001192092896f)}};
    const std::vector<int> sizes = {1, 2, 5};
    for (size_t s = 0; s < sizes.size(); ++s) {
      const auto taps = mg::muse_grid_axis(sizes[s], mg::kMuseVisionGrid);
      bool ok = taps.size() == small[s].size();
      for (size_t i = 0; ok && i < taps.size(); ++i)
        for (int k = 0; k < 2; ++k)
          ok = taps[i][k].index == small[s][i][k].index && taps[i][k].weight == small[s][i][k].weight;
      expect(ok, "grid axis exact taps, size " + std::to_string(sizes[s]));
    }
    {
      const auto taps = mg::muse_grid_axis(32, mg::kMuseVisionGrid);
      bool ok = taps.size() == 32;
      for (int i = 0; ok && i < 32; ++i)
        ok = taps[i][0].index == i && taps[i][0].weight == 1.0f &&
             taps[i][1].index == i && taps[i][1].weight == 0.0f;
      expect(ok, "grid axis identity taps, size 32 (second tap weight 0)");
    }
    {
      // Python reference: size 33, zero-padded edges; the out-of-range floor tap of i=0 and the
      // out-of-range ceil tap of i=32 carry zero weight even though their index is clamped.
      const std::vector<TapPair> want = {
      tap(0, 0.0f, 0, 0.9848484992980957f),
      tap(0, 0.04545454680919647f, 1, 0.9545454382896423f),
      tap(1, 0.07575757801532745f, 2, 0.9242424368858337f),
      tap(2, 0.10606060922145844f, 3, 0.8939393758773804f),
      tap(3, 0.13636364042758942f, 4, 0.8636363744735718f),
      tap(4, 0.1666666716337204f, 5, 0.8333333134651184f),
      tap(5, 0.19696970283985138f, 6, 0.8030303120613098f),
      tap(6, 0.22727273404598236f, 7, 0.7727272510528564f),
      tap(7, 0.25757575035095215f, 8, 0.7424242496490479f),
      tap(8, 0.28787878155708313f, 9, 0.7121211886405945f),
      tap(9, 0.3181818127632141f, 10, 0.6818181872367859f),
      tap(10, 0.3484848439693451f, 11, 0.6515151262283325f),
      tap(11, 0.3787878751754761f, 12, 0.6212121248245239f),
      tap(12, 0.40909090638160706f, 13, 0.5909090638160706f),
      tap(13, 0.43939393758773804f, 14, 0.560606062412262f),
      tap(14, 0.469696968793869f, 15, 0.5303030014038086f),
      tap(15, 0.5f, 16, 0.5f),
      tap(16, 0.5303030014038086f, 17, 0.469696968793869f),
      tap(17, 0.560606062412262f, 18, 0.43939393758773804f),
      tap(18, 0.5909090638160706f, 19, 0.40909090638160706f),
      tap(19, 0.6212121248245239f, 20, 0.3787878751754761f),
      tap(20, 0.6515151262283325f, 21, 0.3484848439693451f),
      tap(21, 0.6818181872367859f, 22, 0.3181818127632141f),
      tap(22, 0.7121211886405945f, 23, 0.28787878155708313f),
      tap(23, 0.7424242496490479f, 24, 0.25757575035095215f),
      tap(24, 0.7727272510528564f, 25, 0.22727273404598236f),
      tap(25, 0.8030303120613098f, 26, 0.19696970283985138f),
      tap(26, 0.8333333134651184f, 27, 0.1666666716337204f),
      tap(27, 0.8636363744735718f, 28, 0.13636364042758942f),
      tap(28, 0.8939393758773804f, 29, 0.10606060922145844f),
      tap(29, 0.9242424368858337f, 30, 0.07575757801532745f),
      tap(30, 0.9545454382896423f, 31, 0.04545454680919647f),
      tap(31, 0.9848484992980957f, 31, 0.0f)};
      const auto taps = mg::muse_grid_axis(33, mg::kMuseVisionGrid);
      bool ok = taps.size() == 33;
      for (size_t i = 0; ok && i < taps.size(); ++i)
        for (int k = 0; k < 2; ++k)
          ok = taps[i][k].index == want[i][k].index && taps[i][k].weight == want[i][k].weight;
      expect(ok, "grid axis exact taps, size 33 (zero-padded half-pixel centres)");
    }

    // ---- muse_grid_embed: composed [P][1536] table -------------------------------------------------
    {
      const int side = mg::kMuseVisionGrid, dim = v.hidden, gh = 2, gw = 5;
      std::vector<float> table(static_cast<size_t>(side) * side * dim);
      for (int r = 0; r < side; ++r)
        for (int col = 0; col < side; ++col)
          for (int j = 0; j < dim; ++j)
            table[(static_cast<size_t>(r) * side + col) * dim + j] =
                static_cast<float>(r * 1000 + col * 10 + j % 7);
      std::vector<float> out(static_cast<size_t>(gh) * gw * dim, -1.0f);
      mg::muse_grid_embed(gh, gw, table, side, dim, out);
      eq_i(static_cast<int>(out.size()), gh * gw * dim, "grid embed table size [10][1536]");
      eq_f(out[0 * dim + 0], 7527.0f, "grid embed row0 col0 d0");
      eq_f(out[0 * dim + 1535], 7529.0f, "grid embed row0 col0 d1535");
      eq_f(out[(1 * gw + 4) * dim + 0], 23783.0f, "grid embed row1 col4 d0");
      eq_f(out[(1 * gw + 4) * dim + 1535], 23785.0f, "grid embed row1 col4 d1535");
    }

    // ---- muse_window_permute: 3x5 patches per frame, 2 frames --------------------------------------
    {
      const auto p = mg::muse_window_permute(2, 3, 5, 32);
      eq_vec(p.idx, std::vector<int>{0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,
                                     15,16,17,18,19,20,21,22,23,24,25,26,27,28,29},
             "window idx (32-patch windows, one per frame)");
      eq_vec(p.inv, p.idx, "window inv[idx[p]] == p");
      const std::vector<std::array<int, 2>> want_pos = {
          {1,1},{2,1},{3,1},{4,1},{5,1},{1,2},{2,2},{3,2},{4,2},{5,2},{1,3},{2,3},{3,3},{4,3},{5,3},
          {1,1},{2,1},{3,1},{4,1},{5,1},{1,2},{2,2},{3,2},{4,2},{5,2},{1,3},{2,3},{3,3},{4,3},{5,3}};
      expect(p.pos == want_pos, "window pos {col+1, row+1}");
      eq_vec(p.cuw, std::vector<int>{0, 15, 30}, "window cuw boundaries");
    }
    {
      // Ragged windows with a smaller test window: 2 rows x 3 cols of windows per frame, the right
      // edge 1 wide and the bottom edge 1 tall. Never crosses the frame boundary.
      const auto p = mg::muse_window_permute(2, 3, 5, 2);
      eq_vec(p.idx, std::vector<int>{0,1,5,6, 2,3,7,8, 4,9, 10,11,12,13,14,
                                     15,16,20,21, 17,18,22,23, 19,24, 25,26,27,28,29},
             "ragged window idx");
      eq_vec(p.inv, std::vector<int>{0,1,4,5,8,2,3,6,7,9,10,11,12,13,14,15,
                                     16,19,20,23,17,18,21,22,24,25,26,27,28,29},
             "ragged window inv");
      eq_vec(p.cuw, std::vector<int>{0,4,8,10,12,14,15,19,23,25,27,29,30},
             "ragged window cuw boundaries");
      bool ok = p.pos.size() == p.idx.size();
      for (size_t s = 0; ok && s < p.idx.size(); ++s) {
        const int src = p.idx[s], local = src % 15;
        ok = p.pos[s][0] == local % 5 + 1 && p.pos[s][1] == local / 5 + 1;
      }
      expect(ok, "ragged window pos");
    }
    {
      const auto p = mg::muse_window_permute(2, 3, 5, 32, true);
      eq_vec(p.idx, std::vector<int>{0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,
                                     15,16,17,18,19,20,21,22,23,24,25,26,27,28,29},
             "full layers: raster order per frame");
      eq_vec(p.cuw, std::vector<int>{0, 15, 30}, "full layers: frame boundaries");
    }

    // ---- muse_rope: f32 cos/sin for three patch positions -----------------------------------------
    {
      const int dims[8] = {0, 23, 24, 47, 48, 71, 72, 95};
      struct RopeCase {
        int col, row;
        std::array<float, 8> cos, sin;
      };
      const std::vector<RopeCase> gold = {
        {1, 1,
         {0.5403022766113281f, 1.0f, 0.5403022766113281f, 1.0f,
          0.5403022766113281f, 1.0f, 0.5403022766113281f, 1.0f},
         {0.8414709568023682f, 0.00014677993021905422f, 0.8414709568023682f, 0.00014677993021905422f,
          0.8414709568023682f, 0.00014677993021905422f, 0.8414709568023682f, 0.00014677993021905422f}},
        {33, 17,
         {-0.013276747427880764f, 0.9999882578849792f, -0.27516335248947144f, 0.9999969005584717f,
          -0.013276747427880764f, 0.9999882578849792f, -0.27516335248947144f, 0.9999969005584717f},
         {0.9999118447303772f, 0.004843718837946653f, -0.9613974690437317f, 0.0024952562525868416f,
          0.9999118447303772f, 0.004843718837946653f, -0.9613974690437317f, 0.0024952562525868416f}},
        {5, 9,
         {0.28366219997406006f, 0.9999997019767761f, -0.9111302495002747f, 0.9999991059303284f,
          0.28366219997406006f, 0.9999997019767761f, -0.9111302495002747f, 0.9999991059303284f},
         {-0.9589242935180664f, 0.0007338995928876102f, 0.41211849451065063f, 0.0013210189063102007f,
          -0.9589242935180664f, 0.0007338995928876102f, 0.41211849451065063f, 0.0013210189063102007f}}};
      std::vector<std::array<int, 2>> pos;
      for (const auto &g : gold) pos.push_back({g.col, g.row});
      const auto r = mg::muse_rope(pos, v.rope_theta, v.head_dim());
      eq_i(static_cast<int>(r.cos.size()), 3 * v.head_dim(), "rope cos size [3][96]");
      eq_i(static_cast<int>(r.sin.size()), 3 * v.head_dim(), "rope sin size [3][96]");
      for (size_t p = 0; p < gold.size(); ++p) {
        bool ok = true;
        for (int k = 0; k < 8; ++k)
          ok = ok && r.cos[p * 96 + dims[k]] == gold[p].cos[k] && r.sin[p * 96 + dims[k]] == gold[p].sin[k];
        expect(ok, "rope exact f32 at col=" + std::to_string(gold[p].col) +
                       " row=" + std::to_string(gold[p].row));
      }
      // dims i and i+48 share their angle; rotate_half pairs (i, i+48) over all 96 dims.
      bool dup = true;
      for (int i = 0; i < 48; ++i)
        dup = dup && r.cos[i] == r.cos[i + 48] && r.sin[i] == r.sin[i + 48];
      expect(dup, "rope dims i and i+48 share cos/sin");
    }

    // Two adjacent patches and distinct color planes catch channel/time swaps and raster drift.
    {
      using xenithium::kernels::bf16_bits;
      const xenithium::util::Image red_green{2, 1, {255, 0, 0, 0, 255, 0}};
      const xenithium::util::Image blue_white{2, 1, {0, 0, 255, 255, 255, 255}};
      const uint16_t hi = bf16_bits(1.f), lo = bf16_bits(-1.f);
      eq_vec(mg::muse_pack_patches({&red_green, 1}, 1, 2),
             std::vector<uint16_t>{hi,lo,lo, hi,lo,lo, lo,hi,lo, lo,hi,lo}, "still repeats RGB per patch");
      const std::array frames{red_green, blue_white};
      eq_vec(mg::muse_pack_patches(frames, 1, 2),
             std::vector<uint16_t>{hi,lo,lo, lo,lo,hi, lo,hi,lo, hi,hi,hi}, "video packs time before RGB");
    }

    // ---- muse_merge_indices: pixel shuffle + scatter ----------------------------------------------
    {
      const auto idx = mg::muse_merge_indices(4, 6);
      eq_vec(idx, std::vector<int>{0,1,6,7, 2,3,8,9, 4,5,10,11,
                                   12,13,18,19, 14,15,20,21, 16,17,22,23},
             "merge indices gh=4 gw=6");
      const int hidden = v.hidden, dim = v.merged_dim();
      std::vector<float> patches(static_cast<size_t>(24) * hidden);
      for (int p = 0; p < 24; ++p)
        for (int j = 0; j < hidden; ++j)
          patches[static_cast<size_t>(p) * hidden + j] = static_cast<float>(p * 100 + j);
      std::vector<float> out(static_cast<size_t>(6) * dim, -1.0f);
      mg::muse_merge(patches, hidden, idx, out);
      eq_i(static_cast<int>(out.size()), 6 * 6144, "merge output [6][6144]");
      // First 2x2 group contains patches 0, 1, 6, 7. All four samples of a
      // channel are contiguous before the next channel begins.
      eq_vec(std::vector<float>(out.begin(), out.begin() + 8),
             std::vector<float>{0, 100, 600, 700, 1, 101, 601, 701}, "merge interleaves patches per channel");
      bool ok = true;
      for (size_t n = 0; n < idx.size() / 4; ++n)
        for (int d = 0; d < hidden; ++d)
          for (size_t j = 0; j < 4; ++j)
            ok = ok && out[n * dim + d * 4 + j] == static_cast<float>(idx[n * 4 + j] * 100 + d);
      expect(ok, "merge matches [token, channel, patch] at every position");
      expect(mg::muse_merge_indices(3, 6).empty() && mg::muse_merge_indices(4, 5).empty(),
             "merge indices refuse odd gh / gw");
      std::vector<float> tiny(3, 1.0f), tiny_out(4, -1.0f);
      mg::muse_merge(tiny, 1, std::vector<int>{3, 2, 1, 0}, tiny_out);
      expect(tiny_out[0] == -1.0f, "merge refuses out-of-range source in unsorted idx");
    }
  } catch (const std::exception &e) {
    std::printf("EXCEPTION: %s\n", e.what());
    return 2;
  }
  std::printf("\n%s (%d failure(s))\n", g_fail ? "FAILED" : "OK", g_fail);
  return g_fail ? 1 : 0;
}
