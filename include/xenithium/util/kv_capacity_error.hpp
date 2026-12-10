#pragma once
// The error a model throws, before it touches the device, when a prefill call would write past the end of its slot's KV
// (position + rows > capacity). It is one request's error, not the server's: the batch engine catches it, fails that
// request alone (Event::error_status 400, the counts in the message) and goes on with the others.
// Copyright 2026 nxtlvltech. Added for an unofficial Qwen4-35B-A3B / Arc Pro B70 port of Xenithium; Apache-2.0 (see LICENSE, NOTICE).
#include <cstdint>
#include <stdexcept>
#include <string>

namespace xenithium::util {

class KvCapacityError : public std::runtime_error {
 public:
  KvCapacityError(int64_t pos, int64_t rows, int64_t capacity)
      : std::runtime_error("qwen38 model: the prompt outgrew the KV capacity (slot position " + std::to_string(pos) + " + " + std::to_string(rows) +
                           " rows > capacity " + std::to_string(capacity) + " tokens)"),
        pos_(pos),
        rows_(rows),
        capacity_(capacity) {}
  int64_t pos() const { return pos_; }
  int64_t rows() const { return rows_; }
  int64_t capacity() const { return capacity_; }

 private:
  int64_t pos_, rows_, capacity_;
};

}  // namespace xenithium::util
