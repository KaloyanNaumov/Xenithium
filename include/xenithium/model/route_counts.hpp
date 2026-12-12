// Routing counts per (layer, expert) on disk (XRC1): the input of a MoE model's hot-expert placement.
// uint32 magic "XRC1", int32 layers, int32 experts, then double counts[layers][experts] (dense layers: zero rows).
// Written by the probes' route captures and the server's recorder; read by the server's --hot-rank.
#pragma once

#include <stdexcept>
#include <string>
#include <vector>

namespace xenithium::model {

// A file that is not a ranking at all, or a ranking cut short: empty (a power loss between the rename and the data
// reaching the disk leaves that), a header or a body that ends early, another magic, a count that is not a finite
// number >= 0. It carries no state of any model: the reader's caller may set it aside and start over. (A ranking of
// another model's shape is a plain std::runtime_error: that file is someone's and is never overwritten.)
struct RouteCountsDamaged : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// Throws RouteCountsDamaged on an unreadable, empty or torn file, std::runtime_error on another model shape.
std::vector<double> read_route_counts(const std::string &path, int layers, int experts);

// Writes the file atomically and durably: the bytes go to `path`.tmp, are fsynced, the temporary is renamed over `path`
// and the folder is fsynced, so after a crash or a power loss `path` is the old file or the new one, never an empty or
// a torn one. Throws std::runtime_error (the old file stays, the temporary is removed).
void write_route_counts(const std::string &path, int layers, int experts, const std::vector<double> &counts);

// The checkpoint's own static ranking: `model_dir`/hot-rank.xrc, when the folder has one that reads as this model's.
// False (and `note` saying why) when there is none or it does not read.
bool read_checkpoint_ranking(const std::string &model_dir, int layers, int experts, std::vector<double> &out, std::string &note);

}  // namespace xenithium:model
