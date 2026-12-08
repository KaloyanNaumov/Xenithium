// Xenithium · models/console/console.json: the console's own settings (access, and what later screens add: tariff,
// token prices), readable by its owner only (mode 0600: it holds the console token's hash and the admin token). One
// JSON object of sections; each module reads and writes its own section, typed through a struct:
//
//   struct Tariff {
//     static constexpr std::string_view kSection = "tariff";
//     double price_per_kwh = 0.15;
//     static Tariff from_json(const json::Value &v);  // v is null when the file has no such section
//     json::Value to_json() const;
//   };
//   const Tariff t = store.get<Tariff>();   store.put(t);
#pragma once

#include <concepts>
#include <mutex>
#include <string>
#include <string_view>

#include "xenithium/util/json.hpp"

namespace xenithium::launch::web {

template <class T>
concept StoreSection = requires(const T &t, const json::Value &v) {
  { T::kSection } -> std::convertible_to<std::string_view>;
  { T::from_json(v) } -> std::same_as<T>;
  { t.to_json() } -> std::same_as<json::Value>;
};

class ConsoleStore {
 public:
  explicit ConsoleStore(std::string path);

  // A section as the file holds it now; null when the file or the section is missing.
  [[nodiscard]] json::Value read(std::string_view section) const;
  // Replaces one section and writes the file (atomically, mode 0600). Throws std::runtime_error naming the path.
  void write(std::string_view section, const json::Value &value);

  template <StoreSection T>
  [[nodiscard]] T get() const {
    return T::from_json(read(T::kSection));
  }
  template <StoreSection T>
  void put(const T &v) {
    write(T::kSection, v.to_json());
  }

  [[nodiscard]] const std::string &path() const { return path_; }

 private:
  [[nodiscard]] json::Value load() const;  // the whole file; {} when missing or unreadable

  std::string path_;
  mutable std::mutex mu_;
};

}  // namespace xenithium::launch::web
