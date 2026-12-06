// Xenithium · the catalog's "Adapters" settings: LoRA adapters.
// One entry per setting: the field it fills, its bounds and its description (the help panel and the docs row of
// docs/server-env.md); the default is the field's initialiser.
#include "entries.hpp"

namespace xenithium::settings::entries {

namespace {

constexpr Choice kLoraAdapterNames[] = {{"", "off"}};

constexpr Setting kEntries[] = {
    {.key = "XEN_LORA_ADAPTER", .flag = "--lora", .label = "LoRA adapter", .group = Group::adapters, .kind = Kind::path, .bounds = {.empty_ok = true},
     .names = kLoraAdapterNames, .bind = bind<&serve::Options::lora>(), .value_hint = "DIR", .needs = {Capability::adapters}, .output = Output::numerics,
     .path = PathRole::directory,
     .brief = "A PEFT LoRA adapter (a folder with `adapter_model.safetensors` + `adapter_config.json`) added to the served model at load: its low-rank "
         "deltas run beside the checkpoint's own matrices, on every request.\n"
         "\n"
         "`empty`  no adapter: nothing is read or booked for it, the server runs exactly as without the setting\n"
         "\n"
         "- qwen35 (the dense 27B) and llama. flint and qwen38 refuse it.\n"
         "- Plain LoRA on the attention layers' q / k / v / o and the MLP's gate / up / down. Anything else in the adapter (DoRA, rsLoRA, trained "
         "biases or embeddings, a rank or scale per module, another module) is refused at start, by name.\n"
         "- One adapter per server. Serving the base model again takes a restart without it.\n"
         "- The adapter must be trained on the checkpoint's own base model; the load line names the base it was trained on.\n"
         "\n"
         "Gives: a fine-tune of the served model without re-quantising it.\n"
         "Takes (the 27B, a rank-32 adapter on all seven projections): - decode speed: about an eighth slower. - prompt reading speed: about a "
         "quarter slower on one card, a third on two. - VRAM per card: about 0.7 GiB on one card, 0.3 GiB on two.\n"
         "KV context: the adapter's VRAM comes out of the auto KV pool.\n"
         "Output: changes (the adapted model's replies). The drafters stay the base model's: every reply is still exactly the adapted model's, "
         "fewer guesses may land."},
};

}  // namespace

std::span<const Setting> adapters() { return kEntries; }

}  // namespace xenithium::settings::entries
