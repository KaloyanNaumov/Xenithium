// Xenithium · arch module "inkling2": Inkling 2 Mini (model_type inkling2_loop), served from a `.basalt` pack.
//
// The model folder:
//   config.json        {"model_type": "inkling2_loop", "basalt_file": "<name>.basalt"}
//                      basalt_file is relative to the folder (an absolute path is taken as is). Optional keys:
//                      vocab_size, eos_token_id, pad_token_id, max_position_embeddings (the pack's values replace them
//                      when the pack is open).
//   the pack           19.7 GB: tokenizer/*, experts, experts.layout, gguf, vision/mmproj, meta (model/basalt.hpp)
// Nothing else is required. The tokenizer files (tokenizer.json, vocab.json, merges.txt, token_type.json) and
// chat_template.jinja are sections of the pack: ensure_tokenizer_files writes them into the folder when they are not
// there (the server's start calls it before it loads the tokenizer).
//
// Model: 24 physical layers, 48 visits per token, hidden 2304, 24 query heads on 8 KV heads of 128, relative positions
// (no RoPE), 128 experts with top-8 routing (NVFP4 in layers 0-19, Q8_0 in 20-23), working vocabulary 200,058.
#pragma once

#include <cstdint>
#include <string>

#include "xenithium/model/arch.hpp"
#include "xenithium/model/basalt.hpp"

namespace xenithium::arch::inkling2 {

struct Config {
  int hidden = 2304, layers = 24, visits = 48;
  int q_heads = 24, kv_heads = 8, head_dim = 128, rel_dim = 16;
  int experts = 128, topk = 8, expert_inter = 1152;
  int64_t vocab = 200058;  // the working vocabulary: the padded rows of the checkpoint are not served
  int64_t eos = 200006, pad = 199999;
  int64_t trained_context = 1048576;
  std::string basalt_file;  // as config.json names it
  std::string basalt_path;  // resolved against the folder

  // Throws std::runtime_error that names the key.
  static Config parse(const model::ModelConfig &mc);
  // The pack's values replace config.json's. Throws when the pack is not an inkling2 pack.
  void apply_pack(const model::BasaltFile &pack);
};

// The pack sections the server's tokenizer and chat format read, and the file each becomes in the model folder.
// Writes each file that is not there (overwrite: every file). Returns the number of files written.
int export_tokenizer_files(const model::BasaltFile &pack, const std::string &model_dir, bool overwrite = false);
// The same for a model folder whose config.json names the pack. Does nothing when the folder is not an inkling2
// folder or already holds the files. false + err when the pack does not open or a file cannot be written.
bool ensure_tokenizer_files(const std::string &model_dir, std::string &err);
// Makes a model folder for the pack: config.json (basalt_file = the pack's absolute path) and the tokenizer files.
// Replaces the files of an older folder. Throws std::runtime_error.
void write_model_dir(const std::string &basalt_path, const std::string &model_dir);

model::ArchEntry entry();

}  // namespace xenithium::arch::inkling2
