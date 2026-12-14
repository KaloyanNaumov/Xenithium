// Xenithium · gate route-record: the hot-expert ranking recorded while serving (model/route_record.hpp).
// Written for this engine. Host only: no file before the first save, one read per expert per step, the fold and its
// decay per active period, the file written atomically and read back by the next record, idle periods neither decay nor
// write, a file of another shape neither read nor overwritten; an empty or torn file (a power loss) is no state, set
// aside, recorded over and seeded from the checkpoint's ranking, not a silent "off".
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <utility>
#include <string>
#include <thread>
#include <vector>

#include "xenithium/model/route_counts.hpp"
#include "xenithium/model/route_record.hpp"

namespace {

int g_checks = 0, g_failures = 0;
#define CHECK(cond, ...)                                \
  do {                                                  \
    ++g_checks;                                         \
    if (!(cond)) {                                      \
      ++g_failures;                                     \
      std::printf("[FAIL] %s:%d: ", __FILE__, __LINE__); \
      std::printf(__VA_ARGS__);                         \
      std::printf("\n");                                \
    }                                                   \
  } while (0)

bool near(double a, double b) { return std::fabs(a - b) <= 1e-9 * std::max(1.0, std::fabs(b)); }

}  // namespace

int main() {
  namespace fs = std::filesystem;
  using xenithium::model::RouteRecord;
  const char *tmp = std::getenv("TMPDIR");
  const fs::path dir = fs::path(tmp ? tmp : "/tmp") / ("xen-route-record-" + std::to_string(getpid()));
  fs::remove_all(dir);
  const std::string file = (dir / "experts" / "hot-rank.xrc").string();  // the folder does not exist yet either
  const int L = 3, E = 8;
  const double d = std::pow(0.5, 1.0 / 60);

  {  // a first run: no file; counts, then the first save creates it (and its folder)
    RouteRecord r(L, E, file, 0.05);
    CHECK(r.ok() && !r.loaded() && !fs::exists(file), "no file: not loaded, nothing written yet (%s)", r.status().c_str());
    CHECK(r.saves() == 0 && r.since_save_s() < 0, "nothing written yet: no saves, no age");
    const int32_t a[] = {1, 2, 2, 1, 7, -1, 9};  // two rows naming 1 and 2: one read each; out-of-range ids ignored
    r.add_step(0, a, 7);
    const int32_t b[] = {2, 3};
    r.add_step(0, b, 2);  // the next step: 2 counts again
    r.add_step(2, b, 2);
    CHECK(near(r.pending(), 7), "one read per expert per step: pending %g (want 7)", r.pending());
    CHECK(!r.due(), "not due before the period");
    std::this_thread::sleep_for(std::chrono::milliseconds(60));
    CHECK(r.due(), "due after the period");
    CHECK(r.save() && fs::exists(file) && !fs::exists(file + ".tmp"), "the first save writes the file (no temporary left): %s", r.status().c_str());
    const auto c = xenithium::model::read_route_counts(file, L, E);
    CHECK(near(c[1], 1) && near(c[2], 2) && near(c[3], 1) && near(c[7], 1) && near(c[2 * E + 2], 1) && near(c[2 * E + 3], 1) && near(c[E + 1], 0),
          "the file holds the period's reads (layer 0: e1 1, e2 2, e3 1, e7 1; layer 2: e2, e3 1)");
    CHECK(r.saves() == 1 && r.since_save_s() >= 0 && r.since_save_s() < 5, "one file written: saves 1, age counted (the expert planner's state series)");
    const auto t0 = fs::last_write_time(file);
    CHECK(r.save() && fs::last_write_time(file) == t0 && r.periods() == 1, "an idle period: no decay, no write");
    CHECK(r.saves() == 1, "an idle period writes nothing: still one save");
    // a period with reads: the old scores decay once
    const int32_t e[] = {5};
    r.add_step(1, e, 1);
    CHECK(r.save(), "second save");
    const auto c2 = xenithium::model::read_route_counts(file, L, E);
    CHECK(near(c2[2], 2 * d) && near(c2[E + 5], 1) && r.periods() == 2, "fold: score x 0.5^(1/60) + reads (e2 %.6f, want %.6f)", c2[2], 2 * d);
  }
  {  // the next run reads it back and continues
    RouteRecord r(L, E, file, 60);
    CHECK(r.ok() && r.loaded() && near(r.scores()[2], 2 * d) && near(r.scores()[E + 5], 1), "the next run starts from the saved scores");
    std::vector<double> delta(static_cast<size_t>(L) * E, 0.0);
    delta[4] = 10;  // a device histogram's counts
    r.add_counts(delta);
    CHECK(r.save(), "save after add_counts");
    const auto c = xenithium::model::read_route_counts(file, L, E);
    CHECK(near(c[4], 10) && near(c[2], 2 * d * d), "add_counts folds like add_step (e4 %g, e2 %.6f)", c[4], c[2]);
  }
  {  // another model's shape: not read, never overwritten
    const auto before = fs::file_size(file);
    RouteRecord r(L + 1, E, file, 0);
    CHECK(!r.ok() && !r.loaded(), "a file of another shape is refused (%s)", r.status().c_str());
    const int32_t a[] = {1};
    r.add_step(0, a, 1);
    CHECK(!r.save() && fs::file_size(file) == before, "and never overwritten");
  }
  {  // a power loss left the file empty (the window's hot-rank.xrc, 0 bytes): no state, not "off"; recording goes on
    const std::string empty = (dir / "empty" / "hot-rank.xrc").string();
    fs::create_directories(dir / "empty");
    { std::ofstream(empty, std::ios::binary); }  // 0 bytes
    CHECK(fs::exists(empty) && fs::file_size(empty) == 0, "the empty file is there");
    RouteRecord r(L, E, empty, 0);
    CHECK(r.ok() && !r.loaded() && r.damaged() && !r.seeded(), "an empty file: damaged, not loaded, still ok (%s)", r.status().c_str());
    CHECK(r.status().find("damaged") != std::string::npos && r.status().find("treated as no state") != std::string::npos, "the status says so loudly: %s", r.status().c_str());
    CHECK(!fs::exists(empty) && fs::exists(empty + ".damaged"), "the remains are kept beside it as .damaged");
    const int32_t a[] = {3};
    r.add_step(1, a, 1);
    CHECK(r.save() && fs::exists(empty) && fs::file_size(empty) == 12 + static_cast<uintmax_t>(L) * E * 8, "the first save writes a whole file");
    const auto c = xenithium::model::read_route_counts(empty, L, E);
    CHECK(near(c[E + 3], 1), "and it reads back");
    RouteRecord again(L, E, empty, 0);
    CHECK(again.ok() && again.loaded() && !again.damaged(), "the next start loads it");
  }
  {  // torn files: a header cut short, a body cut short, another magic, a count that is not a number: all damaged
    const std::vector<double> good(static_cast<size_t>(L) * E, 1.0);
    const std::string base = (dir / "torn").string();
    fs::create_directories(base);
    xenithium::model::write_route_counts(base + "/ok.xrc", L, E, good);
    std::string bytes;
    {
      std::ifstream in(base + "/ok.xrc", std::ios::binary);
      bytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    const auto put = [&](const std::string &name, const std::string &data) {
      std::ofstream(base + "/" + name, std::ios::binary).write(data.data(), static_cast<std::streamsize>(data.size()));
      return base + "/" + name;
    };
    std::string nan_body = bytes;
    const double nan = std::nan("");
    std::memcpy(nan_body.data() + 12, &nan, 8);
    std::string neg_body = bytes;
    const double neg = -1.0;
    std::memcpy(neg_body.data() + 12, &neg, 8);
    std::string bad_magic = bytes;
    bad_magic[0] = 'Z';
    const std::pair<const char *, std::string> cases[] = {{"header", bytes.substr(0, 7)}, {"body", bytes.substr(0, bytes.size() - 5)}, {"magic", bad_magic}, {"nan", nan_body}, {"negative", neg_body}};
    for (const auto &[name, data] : cases) {
      const std::string f = put(name, data);
      bool damaged = false, other = false;
      try {
        xenithium::model::read_route_counts(f, L, E);
      } catch (const xenithium::model::RouteCountsDamaged &) {
        damaged = true;
      } catch (const std::exception &) {
        other = true;
      }
      CHECK(damaged && !other, "%s: read as damaged", name);
      RouteRecord r(L, E, f, 0);
      CHECK(r.ok() && r.damaged() && !r.loaded(), "%s: a record over it is no-state and ok", name);
    }
    // another model's shape is NOT damage: not damaged, not ok, kept
    const std::string other = base + "/other.xrc";
    xenithium::model::write_route_counts(other, L + 1, E, std::vector<double>(static_cast<size_t>(L + 1) * E, 1.0));
    RouteRecord r(L, E, other, 0);
    CHECK(!r.ok() && !r.damaged() && fs::exists(other), "another shape: refused, not damage, not moved");
  }
  {  // atomic write: no temporary left; a failed write leaves the old file whole; a leftover partial temporary changes nothing
    const std::string f = (dir / "atomic" / "hot-rank.xrc").string();
    fs::create_directories(dir / "atomic");
    std::vector<double> v(static_cast<size_t>(L) * E, 2.0);
    xenithium::model::write_route_counts(f, L, E, v);
    CHECK(!fs::exists(f + ".tmp") && near(xenithium::model::read_route_counts(f, L, E)[5], 2), "a write leaves the file whole and no temporary");
    {  // a crash mid-write of the next save: a partial temporary beside the good file
      std::ofstream t(f + ".tmp", std::ios::binary);
      t.write("XRC1", 4);
    }
    RouteRecord r(L, E, f, 0);
    CHECK(r.ok() && r.loaded() && !r.damaged() && near(r.scores()[5], 2), "the good file is what is read, the partial temporary ignored");
    const int32_t a[] = {1};
    r.add_step(0, a, 1);
    CHECK(r.save() && !fs::exists(f + ".tmp"), "the next save replaces the partial temporary");
    bool threw = false;
    try {
      xenithium::model::write_route_counts((dir / "nonexistent-folder" / "x.xrc").string(), L, E, v);
    } catch (const std::runtime_error &) {
      threw = true;
    }
    CHECK(threw, "a write that cannot happen throws (the record keeps its scores and retries)");
    // a write onto a path whose rename fails (a directory in the way): throws, the temporary is removed
    const std::string blocked = (dir / "atomic" / "blocked.xrc").string();
    fs::create_directories(blocked);
    threw = false;
    try {
      xenithium::model::write_route_counts(blocked, L, E, v);
    } catch (const std::runtime_error &) {
      threw = true;
    }
    CHECK(threw && !fs::exists(blocked + ".tmp"), "a failed rename throws and leaves no temporary");
  }
  {  // seeding from the checkpoint's own ranking
    const std::string ck = (dir / "ckpt").string();
    fs::create_directories(ck);
    std::vector<double> got;
    std::string note;
    CHECK(!xenithium::model::read_checkpoint_ranking(ck, L, E, got, note) && note.find("no ranking of its own") != std::string::npos, "no checkpoint ranking: said so (%s)", note.c_str());
    std::vector<double> s(static_cast<size_t>(L) * E, 0.0);
    s[7] = 9;
    xenithium::model::write_route_counts(ck + "/hot-rank.xrc", L, E, s);
    CHECK(xenithium::model::read_checkpoint_ranking(ck, L, E, got, note) && near(got[7], 9), "the checkpoint's ranking reads (%s)", note.c_str());
    CHECK(!xenithium::model::read_checkpoint_ranking(ck, L + 1, E, got, note), "another shape: not used (%s)", note.c_str());
    const std::string empty = (dir / "seed" / "hot-rank.xrc").string();
    fs::create_directories(dir / "seed");
    { std::ofstream(empty, std::ios::binary); }
    RouteRecord r(L, E, empty, 0);
    CHECK(r.damaged() && r.seed(got) && r.seeded() && near(r.scores()[7], 9), "a damaged record takes the seed");
    CHECK(!r.seed(s), "the seed is taken once");
    const int32_t a[] = {2};
    r.add_step(0, a, 1);
    CHECK(r.save() && near(xenithium::model::read_route_counts(empty, L, E)[7], 9 * d) && near(xenithium::model::read_route_counts(empty, L, E)[2], 1), "the first save folds the reads into the seed");
    RouteRecord good(L, E, empty, 0);
    CHECK(!good.seed(s) && good.loaded(), "a record that loaded its file takes no seed");
  }
  {  // no path: kept in memory
    RouteRecord r(L, E, "", 0);
    const int32_t a[] = {0};
    r.add_step(0, a, 1);
    CHECK(r.save() && near(r.scores()[0], 1), "an empty path keeps the scores in memory");
  }
  {  // the planner's phases and a freeze: the file follows the weighted load, a restart reads it back, a frozen record stands still
    const std::string f2 = (dir / "phases" / "hot-rank.xrc").string();
    const size_t n = static_cast<size_t>(L) * E;
    std::vector<double> dec(n, 0.0), pf(n, 0.0), mix(n, 0.0);
    dec[3] = 50;                        // decode reads expert 3 of layer 0
    pf[6] = 4096.0 * 8 / 4;             // a chunk's picks name expert 6 of layer 0
    for (size_t i = 0; i < n; ++i) mix[i] = 1.0 * dec[i] + 0.01 * pf[i];  // the engine's combine_loads with the weights 1 / 0.01
    std::vector<double> boot;
    {
      RouteRecord r(L, E, f2, 0);
      r.add_counts(mix);
      CHECK(r.save() && r.saves() == 1 && near(r.scores()[3], 50) && near(r.scores()[6], 0.01 * 4096 * 2), "the file follows the weighted load of both phases (%g / %g)", r.scores()[3], r.scores()[6]);
      boot = r.scores();
    }
    const auto bytes = [&](const std::string &p) {
      std::ifstream in(p, std::ios::binary);
      return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    };
    const std::string at_boot = bytes(f2);
    {  // a restart: the file is read back as it was written, and the next run's placement ranks by it
      RouteRecord r(L, E, f2, 0);
      CHECK(r.loaded() && r.scores() == boot, "state round trip: the scores come back exactly");
      r.set_frozen(true);  // a comparable run: pause from the start
      r.add_counts(pf);
      CHECK(r.save() && r.saves() == 0 && r.scores() == boot && r.pending() == 0, "frozen: counts dropped, nothing folded, nothing written");
      CHECK(bytes(f2) == at_boot, "frozen: the file is the boot ranking, byte for byte");
      r.set_frozen(false);
      r.add_counts(pf);
      CHECK(r.save() && r.saves() == 1 && r.scores()[6] > boot[6] + 100 && bytes(f2) != at_boot, "unfrozen: it records again from the scores held at the freeze");
    }
  }
  fs::remove_all(dir);
  std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
