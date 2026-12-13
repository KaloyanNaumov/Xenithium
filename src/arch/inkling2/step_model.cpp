// Xenithium · the inkling2 adapter over the model (include/xenithium/arch/inkling2/step_model.hpp). The adapter's code
// is in the header (a host test runs it over a fake model). This file makes the server's one.
#include "xenithium/arch/inkling2/step_model.hpp"

#include <utility>

namespace xenithium::arch::inkling2 {

std::unique_ptr<StepAdapter> make_step_model(Model &m, int prefill_chunk, std::function<void()> on_begin) {
  auto a = std::make_unique<StepAdapter>(m, prefill_chunk);
  a->on_begin(std::move(on_begin));
  return a;
}

}  // namespace xenithium::arch::inkling2
