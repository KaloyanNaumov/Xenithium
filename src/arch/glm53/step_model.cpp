// Xenithium · the glm53 adapter over the device model (include/xenithium/arch/glm53/step_model.hpp). The adapter's code
// is the template in the header; this file instantiates it for glm53::Model, so serve.cpp needs only core::StepModel.
#include "xenithium/arch/glm53/step_model.hpp"

#include <utility>

#include "xenithium/arch/glm53/model.hpp"

namespace xenithium::arch::glm53 {

template class StepAdapter<Model>;

std::unique_ptr<core::StepModel> make_step_model(Model &m, int prefill_chunk, std::function<void()> on_begin) {
  auto a = std::make_unique<StepAdapter<Model>>(m, prefill_chunk);
  a->on_begin(std::move(on_begin));
  return a;
}

}  // namespace xenithium::arch::glm53
