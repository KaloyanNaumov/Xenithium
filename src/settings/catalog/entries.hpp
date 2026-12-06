// Xenithium · the catalog's group files (src/settings/catalog/<group>.cpp): one function per group returns its
// entries. catalog.cpp lists them explicitly (a static library drops self-registered objects nothing references).
#pragma once

#include <span>

#include "xenithium/settings/setting.hpp"

namespace xenithium::settings::entries {

std::span<const Setting> model_network();
std::span<const Setting> capacity();
std::span<const Setting> speculative();
std::span<const Setting> prompt();
std::span<const Setting> numerics();
std::span<const Setting> trained_select();
std::span<const Setting> sampling();
std::span<const Setting> queue();
std::span<const Setting> runtime();
std::span<const Setting> diagnostics();
std::span<const Setting> adapters();

}  // namespace xenithium::settings::entries
