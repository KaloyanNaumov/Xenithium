// Xenithium · the browser app inside the launcher (assets.hpp).
#include "assets.hpp"

#include "api_error.hpp"

namespace xenithium::launch::web {

namespace {

// Vite names every bundled asset by its content hash (assets/index-B3d4Q7xi.js): a name never changes its bytes, so
// browsers may keep them. index.html and the unhashed files are revalidated with their ETag every time.
constexpr std::string_view kHashedPrefix = "/assets/";
constexpr std::string_view kKeepForever = "public, max-age=31536000, immutable";
constexpr std::string_view kRevalidate = "no-cache";
// Nothing from another origin (the app bundles its fonts and scripts); inline styles are Svelte's transitions.
constexpr std::string_view kContentPolicy =
    "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'self'";

bool etag_matches(const std::string *if_none_match, std::string_view etag) {
  if (!if_none_match) return false;
  std::string_view list = *if_none_match;
  if (list == "*") return true;
  while (!list.empty()) {
    const size_t comma = list.find(',');
    std::string_view one = list.substr(0, comma);
    while (one.starts_with(' ')) one.remove_prefix(1);
    while (one.ends_with(' ')) one.remove_suffix(1);
    if (one.starts_with("W/")) one.remove_prefix(2);
    if (one == etag) return true;
    if (comma == std::string_view::npos) break;
    list.remove_prefix(comma + 1);
  }
  return false;
}

}  // namespace

std::span<const Asset> assets() { return {embedded::kAssets, embedded::kAssetCount}; }

bool assets_are_placeholder() { return embedded::kPlaceholder; }

const Asset *find_asset(std::string_view path) {
  if (path == "/") path = "/index.html";
  for (const Asset &a : assets())
    if (a.path == path) return &a;
  return nullptr;
}

bool serve_asset(const http::Request &req, Response &res) {
  const Asset *a = find_asset(req.path);
  if (!a) return false;
  const HeaderList headers = {{"ETag", std::string(a->etag)},
                              {"Cache-Control", std::string(a->path.starts_with(kHashedPrefix) ? kKeepForever : kRevalidate)},
                              {"Referrer-Policy", "no-referrer"},
                              {"Content-Security-Policy", std::string(kContentPolicy)}};
  if (etag_matches(req.header("if-none-match"), a->etag)) res.send(status::kNotModified, "", "", headers);
  else res.send(status::kOk, a->content_type, a->bytes(), headers);
  return true;
}

}  // namespace xenithium::launch::web
