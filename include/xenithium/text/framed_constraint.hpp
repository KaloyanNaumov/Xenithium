// A constraint for a chat format that writes its reasoning and its answer as separate messages (Muse:
// " to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>ANSWER"): no single token ends the reasoning, as
// </think> does elsewhere, so the constraint follows the headers.
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "xenithium/core/engine.hpp"

namespace xenithium::text {

// The headers as token ids. The reply starts right after the generation prompt's "<|start|>assistant".
struct MessageFrame {
  std::vector<int32_t> think;   // opens a reasoning message at the reply's start
  std::vector<int32_t> answer;  // opens the answer there, without reasoning
  int32_t end = -1;             // ends the reasoning message
  std::vector<int32_t> next;    // the answer message's whole header after it
  int64_t vocab = 0;            // the masks' length in tokens
  [[nodiscard]] bool valid() const { return !think.empty() && !answer.empty() && end >= 0 && !next.empty() && vocab > 0; }
};

// `inner` on the answer's text only: the reply opens with one of the two headers, the reasoning is free, and after it
// the answer's header is the only continuation. `inner` must constrain from its first token (no start_after).
[[nodiscard]] std::shared_ptr<const core::ConstraintSpec> frame_constraint(std::shared_ptr<const core::ConstraintSpec> inner,
                                                                           std::shared_ptr<const MessageFrame> frame);

// `reply` (ChatFormat::calls_or_answer_grammar) until it may end right after the token `message`: that was the answer's
// header, and `inner` constrains the rest. A reply that calls tools never gets there. `end` is a token that ends a reply.
[[nodiscard]] std::shared_ptr<const core::ConstraintSpec> answer_or_calls_constraint(std::shared_ptr<const core::ConstraintSpec> inner,
                                                                                     std::shared_ptr<const core::ConstraintSpec> reply,
                                                                                     int32_t message, int32_t end);

}  // namespace xenithium::text
