// Xenithium · gate route-record: the hot-expert ranking recorded while serving (model/route_record.hpp).
// Written for this engine. Host only: no file before the first save, one read per expert per step, the fold and its
// decay per active period, the file written atomically and read back by the next record, idle periods neither decay nor
// write, a file of another shape neither read nor overwritten; an empty, zeroed or cut file (a power loss) set aside and
// recorded anew, a file of another format kept.
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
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
    const auto t0 = fs::last_write_time(file);
    CHECK(r.save() && fs::last_write_time(file) == t0 && r.periods() == 1, "an idle period: no decay, no write");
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
  {  // what a power loss leaves (empty, zeroed, cut short) is no state: set aside, and recording goes on
    const std::string torn = (dir / "torn" / "hot-rank.xrc").string();
    fs::create_directories(dir / "torn");
    const auto put = [&](const std::string &bytes) { std::ofstream(torn, std::ios::binary).write(bytes.data(), static_cast<std::streamsize>(bytes.size())); };
    xenithium::model::write_route_counts(torn, L, E, std::vector<double>(static_cast<size_t>(L) * E, 1.0));
    const auto whole = fs::file_size(torn);
    const std::string header("XRC1\x03\0\0\0\x08\0\0\0", 12);
    std::string nan_body = header + std::string(whole - header.size(), '\0');
    const double nan = std::nan("");
    std::memcpy(nan_body.data() + 12, &nan, 8);
    const std::pair<const char *, std::string> cases[] = {{"empty", ""}, {"zeroed", std::string(whole, '\0')}, {"cut in the header", header.substr(0, 7)},
                                                          {"cut in the body", header + std::string(20, '\1')}, {"not a number", nan_body}};
    for (const auto &[name, bytes] : cases) {
      put(bytes);
      RouteRecord r(L, E, torn, 0);
      CHECK(r.ok() && !r.loaded(), "%s: no state, not refused (%s)", name, r.status().c_str());
      CHECK(fs::exists(torn + ".damaged") && fs::file_size(torn + ".damaged") == bytes.size(), "%s: kept aside", name);
      const int32_t a[] = {3};
      r.add_step(1, a, 1);
      CHECK(r.save() && fs::exists(torn) && fs::file_size(torn) == whole && !fs::exists(torn + ".tmp"), "%s: the next save writes a whole file (%s)", name, r.status().c_str());
      RouteRecord again(L, E, torn, 0);
      CHECK(again.loaded(), "%s: and the next start loads it", name);
      fs::remove(torn + ".damaged");
    }
    const std::string other = "not a ranking file at all";
    put(other);
    RouteRecord r(L, E, torn, 0);
    CHECK(!r.ok() && fs::file_size(torn) == other.size() && !fs::exists(torn + ".damaged"), "another format: refused and left where it is");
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
    CHECK(r.ok() && r.loaded() && r.damage().empty() && near(r.scores()[5], 2), "the good file is what is read, the partial temporary ignored");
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
    CHECK(!r.damage().empty() && r.seed(got) && r.seeded() && near(r.scores()[7], 9), "a damaged record takes the seed");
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
  fs::remove_all(dir);
  std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
