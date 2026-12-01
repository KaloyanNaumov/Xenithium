// Xenithium · deepseek41: the switches of the prompt group's stream path (glm53's, model_group.cpp). The stream path
// and its exchange mode are ON by default (lead decision 2026-12-01: P1 TTFT 49 s -> 20 s at full memory, fed 501/512,
// PPL 1.9105); XEN_DS_PROMPT_STREAM=0 gives the load and the group pass of the code before the stream path.
//   XEN_DS_PROMPT_STREAM=1          (default) the stream path: in a group layer with enough cold pairs, the cold experts go through
//                                   a VRAM ring to the card (moe_rows_picks), not to the CPU pool
//   XEN_DS_PROMPT_STREAM_MIB        VRAM per card for the ring and the stream's buffers (default 1536); taken out of the
//                                   hot-set budget at load
//   XEN_DS_PROMPT_STREAM_EXPERTS=1  expert passes (one sort of a call's picks), else row passes
//   XEN_DS_PROMPT_STREAM_OVERLAP=1  the ring copies on the copy engine, else on the compute queue
//   XEN_DS_PROMPT_STREAM_XCHG=1     (default) the stream path stays on with the live expert exchange (the hot tables are rebuilt at
//                                   each group call); without it the exchange turns the stream path off
//   XEN_DS_PROMPT_STREAM_PASS       rows per pass (default 512, at least 32)
//   XEN_DS_PROMPT_STREAM_RATIO      a layer streams when its cold pairs >= RATIO x its cold experts (default 12)
#pragma once

#include <cstdint>
#include <cstdlib>

namespace xenithium::arch::deepseek41 {

struct PromptStreamEnv {
  bool on = true, experts = false, overlap = false, xchg = true;
  int pass_rows = 512;
  double ratio = 12.0;
  int64_t mib = 1536;
  // The VRAM per card that the load takes out of the hot-set budget for the stream (0 when the stream is off)
  int64_t reserve_bytes() const { return on ? mib << 20 : 0; }
};

inline PromptStreamEnv prompt_stream_env() {
  auto num = [](const char *name, double def) {
    const char *v = std::getenv(name);
    return v && v[0] ? std::atof(v) : def;
  };
  PromptStreamEnv e;
  e.on = num("XEN_DS_PROMPT_STREAM", 1) != 0;
  e.experts = num("XEN_DS_PROMPT_STREAM_EXPERTS", 0) != 0;
  e.overlap = num("XEN_DS_PROMPT_STREAM_OVERLAP", 0) != 0;
  e.xchg = num("XEN_DS_PROMPT_STREAM_XCHG", 1) != 0;
  const double pr = num("XEN_DS_PROMPT_STREAM_PASS", 512);
  e.pass_rows = pr < 32 ? 32 : static_cast<int>(pr);
  e.ratio = num("XEN_DS_PROMPT_STREAM_RATIO", 12.0);
  const double mb = num("XEN_DS_PROMPT_STREAM_MIB", 1536);
  e.mib = mb < 64 ? 64 : static_cast<int64_t>(mb);
  return e;
}

}  // namespace xenithium::arch::deepseek41
