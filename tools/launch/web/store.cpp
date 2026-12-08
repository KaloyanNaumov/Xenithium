// Xenithium · models/console/console.json (store.hpp).
#include "store.hpp"

#include "secrets.hpp"
#include "settings.hpp"

namespace xenithium::launch::web {

ConsoleStore::ConsoleStore(std::string path) : path_(std::move(path)) {}

json::Value ConsoleStore::load() const {
  std::string text;
  json::Value v;
  if (!read_text(path_, text) || !json::parse(text, v) || !v.is_object()) return json::Value::object();
  return v;
}

json::Value ConsoleStore::read(std::string_view section) const {
  std::lock_guard<std::mutex> g(mu_);
  const json::Value all = load();
  const json::Value *s = all.get(section);
  return s ? *s : json::Value();
}

void ConsoleStore::write(std::string_view section, const json::Value &value) {
  std::lock_guard<std::mutex> g(mu_);
  json::Value all = load();
  all.set(section, value);
  write_private_file(path_, json::dump(all) + "\n");  // it holds the console token's hash and the admin token
}

}  // namespace xenithium::launch::web
