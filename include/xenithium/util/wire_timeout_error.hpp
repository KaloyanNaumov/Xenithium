// Xenithium · a wait between the cards expired in a model call (no SYCL).
//
// The sums of that call may hold rows that never arrived, so nothing it produced counts. The model throws this after it
// has readied its wires again and marked the slots: the batch engine computes the requests on `slots` again
// and goes on with the rest.
#pragma once

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace xenithium::util {

class WireTimeoutError : public std::runtime_error {
 public:
  // prompt: a prompt call (it is over, no part of it is pending), else a decode step.
  WireTimeoutError(const std::string &what, std::vector<int> slots, bool prompt) : std::runtime_error(what), slots_(std::move(slots)), prompt_(prompt) {}
  [[nodiscard]] const std::vector<int> &slots() const { return slots_; }
  [[nodiscard]] bool prompt() const { return prompt_; }

 private:
  std::vector<int> slots_;
  bool prompt_;
};

}  // namespace xenithium::util
