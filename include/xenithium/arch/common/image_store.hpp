// Xenithium · the image rows a running request's prompt names, for every vision tower (Qwen3-VL family, Muse,
// NemoChonk's Pixtral).
//
// An image registered by the server (any thread) gets `tokens` consecutive rows of a pool on every card and a range of
// virtual token ids [base, base + tokens): base >= the vocabulary, issued once and never reused (a content key finds an
// image already held, so the same picture sent again gets the same ids and the prefix cache can continue a
// conversation over it; an evicted image registered again gets new ids, so a cached prefix can never meet another
// image's rows). The pool lives on EVERY card because every card's embedding gather reads it. The engine thread calls
// prepare() over a prefill chunk's tokens: images not yet encoded are encoded then, and the chunk's ids are mapped for
// the device to vocab + pool row (the gather reads rows >= vocab from the pool). A Lease keeps an image's rows while its
// request lives; rows of images without a lease are evicted least recently used first when a new image needs room.
// The engine can also encode a prompt's images ahead of its prefill calls, in parts with other requests' decode steps
// between them (encode_ahead / encode_advance: core::StepModel::prefill_inputs_*); prepare() then finds them encoded.
//
// The store is one implementation over any tower that meets ImageTower: a tower encodes one image or several at once
// (can_begin says whether the next fits beside those under way), in parts of a time budget, and reports each finished
// encode by the tag it began with.
#pragma once

#include <algorithm>
#include <chrono>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <ranges>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "xenithium/arch/common/encode_times.hpp"
#include "xenithium/arch/common/image_store_fwd.hpp"
#include "xenithium/model/vision.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/util/image.hpp"

namespace xenithium::arch {

// What the store needs of a preprocessed image: its patch grid (before merging), its size at the tower, its prompt
// tokens after merge x merge patches become one, and a key of its content (the same pixels at the same size: the same
// key). A video's temporal patch says so with `video`.
template <class In>
concept ImageInput = requires(const In &in, int merge) {
  { in.gh } -> std::convertible_to<int>;
  { in.gw } -> std::convertible_to<int>;
  { in.width } -> std::convertible_to<int>;
  { in.height } -> std::convertible_to<int>;
  { in.patches_n() } -> std::convertible_to<int>;
  { in.tokens(merge) } -> std::convertible_to<int>;
  { in.content_key() } -> std::convertible_to<uint64_t>;
  { in.patches.size() } -> std::convertible_to<size_t>;
};

// What the store needs of a tower: its config (merge, image_token, optionally video_token), its input, the most
// patches one image may have and the values in one, the width of a projected row, and the encodes in parts.
template <class T>
concept ImageTower = ImageInput<typename T::Input> &&
                     requires(T &t, const T &ct, const typename T::Input &in, const std::vector<void *> &dst, uint64_t tag, double ms, int patches) {
                       requires requires(const typename T::Config &c) {
                         { c.merge } -> std::convertible_to<int>;
                         { c.image_token } -> std::convertible_to<int32_t>;
                       };
                       { ct.max_patches() } -> std::convertible_to<int>;
                       { ct.values_per_patch() } -> std::convertible_to<size_t>;
                       { ct.out_dim() } -> std::convertible_to<int>;
                       { ct.can_begin(patches) } -> std::same_as<bool>;
                       t.encode_begin(in, dst, tag);
                       { t.encode_advance(ms) } -> std::same_as<bool>;
                       { t.take_finished() } -> std::ranges::range;
                       t.encode_drop();
                       { ct.encoding() } -> std::same_as<bool>;
                       { ct.encodes_under_way() } -> std::convertible_to<int>;
                     };

// What add() says when it refuses an image: why (the caller's answer differs: send a smaller image, or retry) and a
// message naming the values.
struct ImageAddError {
  ImageRefusal why = ImageRefusal::never_fits;
  std::string message;
};

namespace image_rows {

// One encoded image as the encode's log line counts it.
struct ImageFacts {
  bool video = false;
  int patches = 0, tokens = 0;
  int width = 0, height = 0;
};

// The images one prepare() or one encode ahead encoded, printed as one line: their sizes, the tower's parts and cards,
// their host time before the tower.
struct EncodeLog {
  int images = 0, frames = 0;  // frames: a video's temporal patches
  int64_t patches = 0, tokens = 0;
  int width = 0, height = 0;  // the image's size at the tower, named when the job encoded one image
  EncodeTimes times{};  // the images' own times summed: the copies, the most cards one ran on, the op split
  double wall_ms = 0;   // the tower's wall time over the job's calls (images that ran at once overlap in times)
  double build_ms = 0;  // of it, oneDNN building kernels
  int parts = 0;        // the calls it ran in
  int at_once = 1;      // the most images the tower encoded at once
  util::ImageHostMs host{};

  void add(const ImageFacts &f, const util::ImageHostMs &h, const EncodeTimes &t);
  void print() const;
};

// The first pool row of a gap of `tokens` rows between the held images (row, tokens), or -1: no room.
[[nodiscard]] int64_t first_fit(std::vector<std::pair<int64_t, int>> held, int64_t rows, int tokens);
// A pool of `bytes` on every card of `fab`, ready for the other cards' copies; throws (nothing left allocated) when a
// card has no room.
[[nodiscard]] std::vector<void *> alloc_pools(Fabric &fab, size_t bytes);
void release_pools(Fabric &fab, const std::vector<void *> &pools);
// The host time oneDNN has spent building kernels so far (an encode's build_ms is the difference).
[[nodiscard]] double kernel_build_ms();
// A virtual id that names no held image (an evicted image's id resumed from a stale prompt): said once per store.
void warn_unheld(int32_t id);

}  // namespace image_rows

template <class Tower>
class ImageStore {
  // Checked here rather than on the template's parameter, so image_store_fwd.hpp can name the store without this header.
  static_assert(ImageTower<Tower>, "an image store's tower meets ImageTower");

 public:
  using Input = typename Tower::Input;
  using Config = typename Tower::Config;

  // rows: the pool's rows per card (the most image tokens held at once); a pool on every card of `fab`, rows as wide
  // as the tower's projection (pool_bytes(rows, tower->out_dim()) each).
  ImageStore(Fabric &fab, std::unique_ptr<Tower> tower, const Config &vc, int64_t vocab, int64_t rows)
      : fab_(fab), tower_(std::move(tower)), vc_(vc), vocab_(vocab), rows_(rows), row_bytes_(static_cast<size_t>(tower_->out_dim()) * 2) {
    if (rows_ <= 0) throw std::invalid_argument("image store: no image rows");
    next_base_ = vocab_;
    pool_ = image_rows::alloc_pools(fab_, pool_bytes(rows_, tower_->out_dim()));
  }
  ImageStore(const ImageStore &) = delete;
  ImageStore &operator=(const ImageStore &) = delete;
  ~ImageStore() { image_rows::release_pools(fab_, pool_); }

  // The bytes of one card's pool: rows of `row_width` bf16 values, plus a page of slack for the gathers' tails.
  static size_t pool_bytes(int64_t rows, int row_width) { return static_cast<size_t>(rows) * static_cast<size_t>(row_width) * 2 + kPoolSlackBytes; }

  struct Lease {
    int64_t base = 0;  // the first virtual token id
    int tokens = 0;
    ImageStore *store = nullptr;
    uint64_t key = 0;
    ~Lease() {
      if (store) store->release(key);
    }
  };

  // Any thread. The image (preprocessed) under its content key; nullptr + err when it can never fit (the tower or the
  // pool) or the pool cannot hold it now. host: the time it took so far (fetch, decode, resize, patchify); add() times
  // the key and keeps the sum for the encode's log line and stats().
  std::shared_ptr<Lease> add(Input &&in, ImageAddError &err, const util::ImageHostMs &host = {}) {
    const auto refuse = [&err](ImageRefusal why, std::string message) {
      err = {.why = why, .message = std::move(message)};
      return nullptr;
    };
    const int merge = vc_.merge;
    const int tokens = in.tokens(merge);
    const size_t values = static_cast<size_t>(std::max(in.patches_n(), 0)) * tower_->values_per_patch();
    if (in.gh <= 0 || in.gw <= 0 || in.patches_n() <= 0 || in.gh % merge || in.gw % merge || in.patches.size() != values) {
      return refuse(ImageRefusal::never_fits, "invalid image grid " + std::to_string(in.gh) + " x " + std::to_string(in.gw) + " patches (merge " +
                                                  std::to_string(merge) + ", " + std::to_string(in.patches.size()) + " values for " + std::to_string(values) + ")");
    }
    if (in.patches_n() > tower_->max_patches())
      return refuse(ImageRefusal::never_fits,
                    "the image needs " + std::to_string(in.patches_n()) + " patches, more than the tower's " + std::to_string(tower_->max_patches()));
    const auto key_t0 = Clock::now();
    const uint64_t key = std::max<uint64_t>(in.content_key(), 1);  // 0 = no image
    util::ImageHostMs spent = host;
    spent.hash_ms = ms_since(key_t0);
    std::lock_guard<std::mutex> lk(mu_);
    ++stats_.images;
    stats_.host += spent;
    auto it = by_key_.find(key);
    if (it != by_key_.end()) {
      ++stats_.hits;
    } else {
      if (tokens > rows_)
        return refuse(ImageRefusal::never_fits,
                      "the image needs " + std::to_string(tokens) + " tokens, more than the server's image rows (" + std::to_string(rows_) + ")");
      int64_t row = free_row(tokens);
      while (row < 0) {
        if (!evict_one()) return refuse(ImageRefusal::not_now, "the server's image rows are all held by running requests; retry later");
        row = free_row(tokens);
      }
      if (next_base_ + tokens > INT32_MAX) return refuse(ImageRefusal::not_now, "the server ran out of image token ids (restart it)");
      Entry e;
      e.base = next_base_, e.row = row, e.tokens = tokens;
      e.gh = in.gh / merge, e.gw = in.gw / merge;
      e.video = is_video(in);
      e.input = std::make_unique<Input>(std::move(in));
      e.host = spent;
      next_base_ += tokens;
      by_base_[e.base] = key;
      it = by_key_.emplace(key, std::move(e)).first;
    }
    Entry &e = it->second;
    ++e.refs;
    e.used = ++tick_;
    auto lease = std::make_shared<Lease>();
    lease->base = e.base, lease->tokens = e.tokens, lease->store = this, lease->key = key;
    return lease;
  }

  // Engine thread: maps tokens[0, m) for the device (ids >= vocab -> vocab + pool row), encoding the images they name
  // first (one log line per call that encodes). out may equal tokens. An id of no held image maps to the image token
  // (said once). An encode ahead still under way runs to its end first (the tower's scratch holds it).
  void prepare(const int32_t *tokens, int m, int32_t *out) {
    if ((!ahead_.empty() || !in_tower_.empty()) && !encode_advance(0)) throw std::logic_error("image store: an encode ahead run whole stopped early");
    std::vector<uint64_t> todo;
    collect_unencoded(tokens, m, todo);
    image_rows::EncodeLog log;
    if (!run_queue(todo, 0, log)) throw std::logic_error("image store: an encode run whole stopped early");
    if (log.images + log.frames > 0) log.print();
    std::lock_guard<std::mutex> lk(mu_);
    for (int i = 0; i < m; ++i) {
      const int32_t t = tokens[i];
      if (t < vocab_) {
        out[i] = t;
        continue;
      }
      const Entry *e = entry_of(t);
      if (!e || !e->encoded) {
        if (!warned_) image_rows::warn_unheld(t), warned_ = true;
        out[i] = vc_.image_token;
        continue;
      }
      out[i] = static_cast<int32_t>(vocab_ + e->row + (t - e->base));
    }
  }

  // Engine thread, the encode ahead of the prefill calls (core::StepModel::prefill_inputs_*): encode_ahead takes the
  // images tokens[0, m) name that are not encoded yet (held until encoded or dropped; true = some), encode_advance
  // runs about budget_ms of their encodes (<= 0: all of them; one log line when the last ends) and returns true once
  // none is left, encode_drop discards what is left (those images are encoded by a later call).
  bool encode_ahead(const int32_t *tokens, int m) {
    collect_unencoded(tokens, m, ahead_);
    if (ahead_.empty() && in_tower_.empty()) return false;
    if (!ahead_log_) ahead_log_ = std::make_unique<image_rows::EncodeLog>();
    return true;
  }
  [[nodiscard]] bool encode_advance(double budget_ms) {
    if (!ahead_log_) return ahead_.empty() && in_tower_.empty();  // no encode ahead was taken
    if (!run_queue(ahead_, budget_ms, *ahead_log_)) return false;
    ahead_log_->print();
    ahead_log_.reset();
    return true;
  }
  void encode_drop() {
    tower_->encode_drop();
    std::lock_guard<std::mutex> lk(mu_);
    for (const uint64_t key : ahead_) --by_key_.at(key).refs;
    for (const uint64_t key : in_tower_) --by_key_.at(key).refs;
    ahead_.clear();
    in_tower_.clear();
    ahead_log_.reset();
  }

  // Any thread: the image a virtual id names (its first id, tokens and merged grid: the M-RoPE geometry); false = none.
  bool image(int64_t id, model::MropeImage &out) const {
    std::lock_guard<std::mutex> lk(mu_);
    const Entry *e = entry_of(id);
    if (!e) return false;
    out = model::MropeImage{e->base, e->tokens, e->gh, e->gw};
    return true;
  }
  // The token every id-based input (PLE n-grams, penalties) reads at an image position.
  int32_t image_token() const { return vc_.image_token; }
  // The video token, -1 for a tower without video.
  int32_t video_token() const {
    if constexpr (requires { vc_.video_token; }) return vc_.video_token;
    else return -1;
  }
  // That token for a virtual id: the video token at a video frame's ids (where the tower has one), else the image token.
  int32_t pad_token(int64_t id) const {
    if (id < vocab_) return static_cast<int32_t>(id);
    std::lock_guard<std::mutex> lk(mu_);
    const Entry *e = entry_of(id);
    return e && e->video && video_token() >= 0 ? video_token() : vc_.image_token;
  }
  int64_t vocab() const { return vocab_; }
  // Card c's image rows; throws std::out_of_range for a card the store does not cover (a device kernel handed a
  // pointer read past the list faults on the card and can take the host down with it).
  const void *pool(int c) const { return pool_.at(static_cast<size_t>(c)); }
  int cards() const { return static_cast<int>(pool_.size()); }
  int64_t rows() const { return rows_; }
  const Config &config() const { return vc_; }
  int64_t max_pixels = 0;  // the server's cap (preprocess)

  // Tower placement (--vision-tower dynamic; core::TowerPlacement drives it on the engine thread; VisionTowerOptions::keep_host).
  // Members of the template, so only a store whose tower has these calls (VisionStore) instantiates them.
  //   tower_resident: the tower is on the cards (any thread); tower_bytes: what an upload takes on each card;
  //   tower_busy: an encode under way or waiting; needs_encode: whether tokens[0, m) name an image not encoded yet (it needs the
  //   tower); release_tower / upload_tower: "" or why not (an upload that fails leaves the tower off the cards).
  [[nodiscard]] bool tower_dynamic() const { return tower_->host_bytes() > 0; }
  [[nodiscard]] bool tower_resident() const { return tower_->resident(); }
  [[nodiscard]] size_t tower_bytes() const { return tower_->bytes(0); }
  [[nodiscard]] size_t tower_host_bytes() const { return tower_->host_bytes(); }
  [[nodiscard]] bool tower_busy() const { return !ahead_.empty() || !in_tower_.empty() || tower_->encoding(); }
  // Whether tokens[0, m) name an image that is not encoded yet: the prompt needs the tower.
  [[nodiscard]] bool needs_encode(const int32_t *tokens, int m) const {
    std::lock_guard<std::mutex> lk(mu_);
    for (int i = 0; i < m; ++i) {
      const Entry *e = entry_of(tokens[i]);
      if (e && !e->encoded) return true;
    }
    return false;
  }
  std::string release_tower() {
    if (tower_busy()) return "an image encode is under way";
    try {
      tower_->release_cards();
    } catch (const std::exception &e) {
      return e.what();
    }
    return {};
  }
  std::string upload_tower() {
    try {
      tower_->upload_cards();
    } catch (const std::exception &e) {
      return e.what();
    }
    return {};
  }
  // The tower's CPU placement (VisionTower::set_host_encode): encodes that begin from now run on the host CPU.
  std::string set_host_encode(bool on, int threads, bool build_now = false) { return tower_->set_host_encode(on, threads, build_now); }
  [[nodiscard]] bool host_encode() const { return tower_->host_encode(); }
  [[nodiscard]] int host_threads() const { return tower_->host_threads(); }
  [[nodiscard]] size_t host_weight_bytes() const { return tower_->host_weight_bytes(); }

  struct Stats {
    uint64_t images = 0, encoded = 0, hits = 0, evicted = 0;  // images: every add() (video frames and hits too)
    double encode_ms = 0;  // the tower's wall time over every encode
    double build_ms = 0;   // of which oneDNN building kernels for new image sizes
    // by where the tower ran each image (its own time, the parts' wall time: images that ran at once overlap): [0] the cards, [1] the host CPU
    struct Placed {
      uint64_t encoded = 0;
      double encode_ms = 0, build_ms = 0;
    } placed[2]{};
    util::ImageHostMs host{};  // the host time of every add() before the tower (hits too: the key finds them last)
  };
  Stats stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    return stats_;
  }

 private:
  using Clock = std::chrono::steady_clock;
  // A page past the last row: the gathers read whole rows, and an allocation is never empty.
  static constexpr size_t kPoolSlackBytes = 4096;

  struct Entry {
    int64_t base = 0;   // virtual ids [base, base + tokens)
    int64_t row = -1;   // pool rows [row, row + tokens)
    int tokens = 0;
    int gh = 0, gw = 0;  // merged grid
    bool video = false;  // a video's temporal patch
    int refs = 0;        // leases, plus one while queued or in the tower
    bool encoded = false;
    uint64_t used = 0;  // LRU tick
    std::unique_ptr<Input> input;  // until encoded
    util::ImageHostMs host{};  // its host time before the tower (the encode's log line)
  };

  static double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }
  static bool is_video(const Input &in) {
    if constexpr (requires { in.video; }) return in.video;
    else return false;
  }
  static image_rows::ImageFacts facts_of(const Input &in, int merge) {
    return {.video = is_video(in), .patches = in.patches_n(), .tokens = in.tokens(merge), .width = in.width, .height = in.height};
  }

  // mu_ held: the image a virtual id names, or nullptr.
  const Entry *entry_of(int64_t id) const {
    if (id < vocab_) return nullptr;
    auto b = by_base_.upper_bound(id);
    if (b == by_base_.begin()) return nullptr;
    --b;
    const Entry &e = by_key_.at(b->second);
    return id < e.base + e.tokens ? &e : nullptr;
  }
  // mu_ held: the first free run of `tokens` pool rows, -1 = none.
  int64_t free_row(int tokens) const {
    std::vector<std::pair<int64_t, int>> held;
    held.reserve(by_key_.size());
    for (const auto &kv : by_key_) held.push_back({kv.second.row, kv.second.tokens});
    return image_rows::first_fit(std::move(held), rows_, tokens);
  }
  // mu_ held: drops the least recently used image no request holds; false = every image is held.
  bool evict_one() {
    auto victim = by_key_.end();
    for (auto e = by_key_.begin(); e != by_key_.end(); ++e)
      if (e->second.refs == 0 && (victim == by_key_.end() || e->second.used < victim->second.used)) victim = e;
    if (victim == by_key_.end()) return false;
    by_base_.erase(victim->second.base);
    by_key_.erase(victim);
    ++stats_.evicted;
    return true;
  }
  void release(uint64_t key) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = by_key_.find(key);
    if (it != by_key_.end() && it->second.refs > 0) --it->second.refs;
  }
  // The images tokens[0, m) name that are not encoded, not in `held` and not in the tower yet, appended to `held`; each
  // gets a reference (held while it encodes outside the lock).
  void collect_unencoded(const int32_t *tokens, int m, std::vector<uint64_t> &held) {
    std::lock_guard<std::mutex> lk(mu_);
    const auto held_or_started = [&](uint64_t key) { return std::ranges::find(held, key) != held.end() || std::ranges::find(in_tower_, key) != in_tower_.end(); };
    for (int i = 0; i < m; ++i) {
      if (tokens[i] < vocab_) continue;
      auto b = by_base_.upper_bound(tokens[i]);
      if (b == by_base_.begin()) continue;
      --b;
      Entry &e = by_key_.at(b->second);
      if (tokens[i] < e.base + e.tokens && !e.encoded && !held_or_started(b->second)) {
        held.push_back(b->second);
        ++e.refs;
      }
    }
  }
  // Every card's pool at a pool row.
  std::vector<void *> rows_of(int64_t row) const {
    std::vector<void *> dst;
    for (void *p : pool_) dst.push_back(static_cast<char *>(p) + static_cast<size_t>(row) * row_bytes_);
    return dst;
  }
  // Starts the tower on the held image `key` (its input stays until encoded: the reference keeps the entry).
  void begin_encode(uint64_t key) {
    const Input *in;
    int64_t row;
    {
      std::lock_guard<std::mutex> lk(mu_);
      const Entry &e = by_key_.at(key);
      in = e.input.get(), row = e.row;
    }
    tower_->encode_begin(*in, rows_of(row), key);
    in_tower_.push_back(key);
  }
  // The tower's encode of `key` ended: the entry is encoded, its reference dropped, its times into the log.
  void encoded(uint64_t key, const EncodeTimes &times, image_rows::EncodeLog &log) {
    std::erase(in_tower_, key);
    std::lock_guard<std::mutex> lk(mu_);
    Entry &e = by_key_.at(key);
    log.add(facts_of(*e.input, vc_.merge), e.host, times);
    e.encoded = true;
    e.input.reset();
    --e.refs;
    ++stats_.encoded;
    typename Stats::Placed &pl = stats_.placed[times.host ? 1 : 0];
    ++pl.encoded, pl.encode_ms += times.total_ms, pl.build_ms += times.build_ms;
  }
  // Starts the queue's images on the tower, in order, while it can take the next one beside those under way.
  void start_queued(std::vector<uint64_t> &queue, image_rows::EncodeLog &log) {
    while (!queue.empty()) {
      int patches = 0;
      {
        std::lock_guard<std::mutex> lk(mu_);
        patches = by_key_.at(queue.front()).input->patches_n();
      }
      if (!tower_->can_begin(patches)) break;  // in order: a large image waits for the cards it needs
      begin_encode(queue.front());
      queue.erase(queue.begin());
    }
    log.at_once = std::max(log.at_once, static_cast<int>(tower_->encodes_under_way()));
  }
  // About budget_ms of the queue's encodes (<= 0: all of them), the ended ones logged; the time into the log and the
  // stats. True once the queue is empty and the tower idle.
  bool run_queue(std::vector<uint64_t> &queue, double budget_ms, image_rows::EncodeLog &log) {
    const auto t0 = Clock::now();
    const double built0_ms = image_rows::kernel_build_ms();
    bool ran = false;
    for (;;) {
      start_queued(queue, log);
      if (!tower_->encoding()) break;
      const double left_ms = budget_ms <= 0 ? 0 : budget_ms - ms_since(t0);
      if (budget_ms > 0 && left_ms <= 0) break;  // the images not started wait for the next part
      const bool idle = tower_->encode_advance(left_ms);
      ran = true;
      for (const auto &f : tower_->take_finished()) encoded(f.tag, f.times, log);
      if (!idle) break;  // an encode under way used the part
    }
    if (ran) {  // the wall time, not the images' own: images that ran at once overlap
      const double wall_ms = ms_since(t0), built_ms = image_rows::kernel_build_ms() - built0_ms;
      log.wall_ms += wall_ms, log.build_ms += built_ms, ++log.parts;
      std::lock_guard<std::mutex> lk(mu_);
      stats_.encode_ms += wall_ms;
      stats_.build_ms += built_ms;
    }
    return queue.empty() && !tower_->encoding();
  }

  Fabric &fab_;
  std::unique_ptr<Tower> tower_;
  Config vc_;
  int64_t vocab_ = 0, rows_ = 0;
  size_t row_bytes_ = 0;
  std::vector<void *> pool_;
  mutable std::mutex mu_;
  std::unordered_map<uint64_t, Entry> by_key_;  // content key -> entry
  std::map<int64_t, uint64_t> by_base_;         // first virtual id -> content key
  int64_t next_base_ = 0;
  uint64_t tick_ = 0;
  Stats stats_;
  bool warned_ = false;
  std::vector<uint64_t> in_tower_;  // engine thread: the images the tower is encoding
  std::vector<uint64_t> ahead_;     // engine thread: the images of the encode ahead not started yet
  std::unique_ptr<image_rows::EncodeLog> ahead_log_;  // what it encoded so far
};

}  // namespace xenithium::arch