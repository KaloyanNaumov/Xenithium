// Routing counts per (layer, expert) on disk (XRC1): the input of a MoE model's hot-expert placement.
// uint32 magic "XRC1", int32 layers, int32 experts, then double counts[layers][experts] (dense layers: zero rows).
// Written by the probes' route captures and the server's recorder; read by the server's --hot-rank.
#pragma once

#include <stdexcept>
#include <string>
#include <vector>

namespace xenithium::model {

// A ranking that holds nothing to lose: empty, all zeros or cut short (what a power loss can leave). Its reader may set
// it aside and start over. Another magic or another model shape is someone's file: a plain std::runtime_error.
struct RouteCountsDamaged : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// Throws RouteCountsDamaged on an empty, zeroed or cut file, std::runtime_error on an unreadable one, another magic or
// another model shape.
std::vector<double> read_route_counts(const std::string &path, int layers, int experts);
// Writes `path`.tmp, syncs it, renames it over `path` and syncs the folder: after a crash or a power loss `path` is the
// old file or the new one. Throws std::runtime_error (the old file stays, the temporary is removed).
void write_route_counts(const std::string &path, int layers, int experts, const std::vector<double> &counts);

// The checkpoint's own static ranking: `model_dir`/hot-rank.xrc, when the folder has one that reads as this model's.
// False (and `note` saying why) when there is none or it does not read.
bool read_checkpoint_ranking(const std::string &model_dir, int layers, int experts, std::vector<double> &out, std::string &note);

}  // namespace xenithium:model
