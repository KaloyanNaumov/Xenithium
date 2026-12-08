// Xenithium · a checkpoint folder's identity (GET /v1/models/{id} `weights_id`): the SHA-256, as 64 hex digits, over
// config.json and every top-level *.safetensors file's name, size and header, in file-name order. It reads a few MB
// whatever the model's size (not the tensors), so the same folder always gives the same id, while a changed header,
// file size or config gives another. Bytes fed, per file: its name, a 0 byte, its size as 8 little-endian bytes, then
// config.json's whole text, or a safetensors file's 8-byte header length and its JSON header. Modification times play
// no part.
#pragma once

#include <optional>
#include <string>

namespace xenithium::model {

// nullopt with `err` naming the file and what is wrong (no config.json, a header past the file's end, a read error).
[[nodiscard]] std::optional<std::string> weights_id(const std::string &model_dir, std::string &err);

}  // namespace xenithium::model
