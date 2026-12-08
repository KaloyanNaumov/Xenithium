// Xenithium · the Lab's experiments as the console keeps them (lab_store.hpp).
#include "lab_store.hpp"

#include <algorithm>
#include <charconv>
#include <filesystem>
#include <stdexcept>

#include "json_out.hpp"
#include "settings.hpp"

namespace xenithium::launch::web {

namespace {

namespace fs = std::filesystem;

constexpr std::string_view kIdPrefix = "exp-";

}  // namespace

std::optional<int64_t> experiment_number(std::string_view id) {
  if (!id.starts_with(kIdPrefix)) return std::nullopt;
  const std::string_view digits = id.substr(kIdPrefix.size());
  int64_t n = 0;
  const auto [end, ec] = std::from_chars(digits.data(), digits.data() + digits.size(), n);
  return ec == std::errc() && end == digits.data() + digits.size() && n > 0 ? std::optional<int64_t>(n) : std::nullopt;
}

LabStore::LabStore(std::string dir) : dir_(std::move(dir)) {}

std::string LabStore::file_of(std::string_view id) const { return join_path(dir_, std::string(id) + ".json"); }

std::vector<json::Value> LabStore::experiments(const std::optional<std::string> &model_id) const {
  std::lock_guard<std::mutex> g(mu_);
  std::vector<std::pair<int64_t, json::Value>> found;
  std::error_code ec;
  for (const fs::directory_entry &e : fs::directory_iterator(dir_, ec)) {
    const std::optional<int64_t> n = experiment_number(e.path().stem().string());
    std::string text;
    json::Value v;
    if (!n || e.path().extension() != ".json" || !read_text(e.path().string(), text) || !json::parse(text, v) || !v.is_object()) continue;
    if (!model_id || string_at(v, "model_id") == *model_id) found.emplace_back(*n, std::move(v));
  }
  std::ranges::sort(found, [](const auto &a, const auto &b) { return a.first > b.first; });
  std::vector<json::Value> out;
  for (auto &[n, v] : found) out.push_back(std::move(v));
  return out;
}

std::string LabStore::next_id() const {
  std::lock_guard<std::mutex> g(mu_);
  int64_t last = 0;
  std::error_code ec;
  for (const fs::directory_entry &e : fs::directory_iterator(dir_, ec))
    if (const std::optional<int64_t> n = experiment_number(e.path().stem().string())) last = std::max(last, *n);
  return std::string(kIdPrefix) + std::to_string(last + 1);
}

void LabStore::save(const json::Value &experiment) {
  const std::optional<std::string> id = string_at(experiment, "id");
  if (!id || !experiment_number(*id)) throw std::runtime_error("a lab experiment without an id of the form exp-<n>");
  std::lock_guard<std::mutex> g(mu_);
  std::error_code ec;
  fs::create_directories(dir_, ec);
  std::string err;
  if (!write_text_atomic(file_of(*id), json::dump(experiment) + "\n", &err)) throw std::runtime_error(err + "; check the disk and the folder's permissions");
}

void LabStore::remove(std::string_view id) {
  if (!experiment_number(id)) return;
  std::lock_guard<std::mutex> g(mu_);
  std::error_code ec;
  fs::remove(file_of(id), ec);
}

}  // namespace xenithium::launch::web
