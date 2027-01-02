// Xenithium · the bodies of /xenithium/v1/control (docs/engine-endpoints.md): the engine's controls as JSON, and a
// posted change read into them or refused with its reason.
#pragma once

#include <string>
#include <variant>

#include "xenithium/core/engine.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::server::control {

// Why a change was not taken: 400 (the body is wrong) or 409 (this server has no such thing to change), and the key.
struct Refusal {
  int status = 400;
  std::string message;
  std::string param;
};

[[nodiscard]] json::Value state_body(const core::Controls &c);

// `body` over the values asked for last: the keys it names change, null sets a number back to the start's value. All of
// it or none: the first key that cannot be taken refuses the whole body.
[[nodiscard]] std::variant<core::ControlValues, Refusal> read_change(const json::Value &body, const core::Controls &c);

}  // namespace xenithium::server::control
