// Xenithium · the benchmark runs this console keeps (bench_runs.hpp).
#include "bench_runs.hpp"

#include <algorithm>
#include <charconv>
#include <filesystem>
#include <stdexcept>

#include "bench_record.hpp"
#include "json_out.hpp"
#include "settings.hpp"
#include "stats.hpp"

namespace xenithium::launch::web {

namespace {

namespace fs = std::filesystem;

constexpr std::string_view kRecordFile = "results.json";

// A run folder's id: its name as a whole number above 0.
std::optional<int64_t> id_of_folder(const std::string &name) {
  int64_t id = 0;
  const auto [end, ec] = std::from_chars(name.data(), name.data() + name.size(), id);
  return ec == std::errc() && end == name.data() + name.size() && id > 0 ? std::optional<int64_t>(id) : std::nullopt;
}

bool of_model(const json::Value &record, const std::string &model_id) {
  const json::Value *model = record.get_object("model");
  return model && string_at(*model, "id") == model_id;
}

bool measured_here(const json::Value &record) { return bool_at(record, "imported") == false; }

}  // namespace

BenchRunStore::BenchRunStore(std::string dir) : dir_(std::move(dir)) {}

std::string BenchRunStore::file_of(int64_t id) const { return join_path(join_path(dir_, std::to_string(id)), std::string(kRecordFile)); }

std::vector<json::Value> BenchRunStore::records() const {
  std::vector<std::pair<int64_t, json::Value>> found;
  std::error_code ec;
  for (const fs::directory_entry &e : fs::directory_iterator(dir_, ec)) {
    const std::optional<int64_t> id = id_of_folder(e.path().filename().string());
    std::string text;
    json::Value v;
    if (id && read_text(file_of(*id), text) && json::parse(text, v) && v.is_object()) found.emplace_back(*id, std::move(v));
  }
  std::ranges::sort(found, [](const auto &a, const auto &b) { return a.first > b.first; });
  std::vector<json::Value> out;
  for (auto &[id, v] : found) out.push_back(std::move(v));
  return out;
}

std::vector<json::Value> BenchRunStore::summaries(const std::optional<std::string> &model_id) const {
  std::lock_guard<std::mutex> g(mu_);
  std::vector<json::Value> out;
  for (const json::Value &r : records())
    if (!model_id || of_model(r, *model_id)) out.push_back(run_summary(r));
  return out;
}

std::optional<json::Value> BenchRunStore::record(int64_t id) const {
  std::lock_guard<std::mutex> g(mu_);
  std::string text;
  json::Value v;
  if (!read_text(file_of(id), text) || !json::parse(text, v) || !v.is_object()) return std::nullopt;
  return v;
}

int64_t BenchRunStore::next_id() const {
  int64_t last = 0;
  std::error_code ec;
  for (const fs::directory_entry &e : fs::directory_iterator(dir_, ec))
    if (const std::optional<int64_t> id = id_of_folder(e.path().filename().string())) last = std::max(last, *id);
  return last + 1;
}

int64_t BenchRunStore::reserve_id() {
  std::lock_guard<std::mutex> g(mu_);
  const int64_t id = next_id();
  std::error_code ec;
  fs::create_directories(join_path(dir_, std::to_string(id)), ec);
  if (ec) throw std::runtime_error("cannot create " + join_path(dir_, std::to_string(id)) + ": " + ec.message() + "; check the folder's permissions");
  return id;
}

void BenchRunStore::release_id(int64_t id) {
  std::lock_guard<std::mutex> g(mu_);
  std::error_code ec;
  fs::remove(join_path(dir_, std::to_string(id)), ec);  // only an empty folder goes
}

void BenchRunStore::save(const json::Value &record) {
  const std::optional<int64_t> id = int_at(record, "id");
  if (!id) throw std::runtime_error("a benchmark record without an id");
  std::lock_guard<std::mutex> g(mu_);
  std::error_code ec;
  fs::create_directories(join_path(dir_, std::to_string(*id)), ec);
  std::string err;
  if (!write_text_atomic(file_of(*id), json::dump(record, json::Style::python) + "\n", &err)) throw std::runtime_error(err + "; check the disk and the folder's permissions");
}

json::Value BenchRunStore::import(const json::Value &content, std::string_view file_name) {
  const int64_t id = reserve_id();
  try {
    const json::Value record = record_of_import(content, id, file_name);
    save(record);
    return run_summary(record);
  } catch (...) {
    release_id(id);
    throw;
  }
}

json::Value BenchRunStore::bands(const std::string &model_id) const {
  std::lock_guard<std::mutex> g(mu_);
  for (const json::Value &r : records()) {
    const json::Value *learned = r.get_array("bands");
    if (of_model(r, model_id) && measured_here(r) && learned && !learned->arr.empty())
      return jobj({{"model_id", jstr(model_id)}, {"run_id", jint(int_at(r, "id").value_or(0))}, {"bands", *learned}});
  }
  return jobj({{"model_id", jstr(model_id)}, {"run_id", jnull()}, {"bands", jarr()}});
}

ModelSpeed BenchRunStore::speed_of(const std::string &model_id) const {
  ModelSpeed speed = assumed_speed();
  std::lock_guard<std::mutex> g(mu_);
  for (const json::Value &r : records()) {
    if (!of_model(r, model_id) || !measured_here(r)) continue;
    if (const json::Value *results = r.get_object("results"))
      if (const json::Value *streams = results->get_array("streams"))
        for (const json::Value &s : streams->arr) {
          const int64_t n = int_at(s, "streams").value_or(0);
          if (n == 1) speed.decode_tps = number_at(s, "per_stream_tok_s").value_or(speed.decode_tps);
          if (n > 0)
            if (const std::optional<double> decode = number_at(s, "decode_tok_s")) speed.decode_tps_by_streams[n] = *decode;
        }
    if (const std::optional<bench::Run> run = measured_run(r)) {
      std::vector<double> rates;
      for (const bench::Headline::Depth &d : bench::headline(*run).prefill)
        if (d.tps > 0) rates.push_back(d.tps);
      if (!rates.empty()) speed.prefill_tps = bench::summarize(rates).median;
    }
    break;  // the newest measured run only
  }
  return speed;
}

}  // namespace xenithium::launch::web
