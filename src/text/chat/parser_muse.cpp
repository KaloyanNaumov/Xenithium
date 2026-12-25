// Xenithium · Muse Glimmer's native tool-call parser.
//
// Muse was tuned on agentic ZCode trajectories and emits calls with ZCode's `atem` markup:
//   <atem:function_calls>
//     <atem:invoke name="WebFetch">
//       <atem:parameter name="url">https://...</atem:parameter>
//     </atem:invoke>
//   </atem:function_calls>
// Route native recipient messages before translating ATEM invocations to qwen3_xml
// for the existing schema typing and indexed tool deltas.
#include "chat_internal.hpp"

namespace xenithium::text::chat::detail {

namespace {

constexpr std::string_view kAtemPrefix = "<atem:";
constexpr std::string_view kCallsOpen = "<atem:function_calls>";
constexpr std::string_view kCallsClose = "</atem:function_calls>";
constexpr std::string_view kInvokeOpen = "<atem:invoke";
constexpr std::string_view kInvokeClose = "</atem:invoke>";
constexpr std::string_view kParamOpen = "<atem:parameter";
constexpr std::string_view kParamClose = "</atem:parameter>";

// The value of `name="..."` (or `name='...'`) in an opening tag.
std::string name_attr(std::string_view tag) {
  const size_t p = tag.find("name=");
  if (p == npos) return {};
  size_t i = p + 5;
  while (i < tag.size() && (tag[i] == ' ' || tag[i] == '\t')) ++i;
  if (i >= tag.size() || (tag[i] != '"' && tag[i] != '\'')) return {};
  const char quote = tag[i++];
  const size_t end = tag.find(quote, i);
  if (end == npos) return {};
  return std::string(tag.substr(i, end - i));
}

// One `<atem:invoke ...>...</atem:invoke>` block -> qwen3_xml for the inner parser.
std::string to_qwen_xml(std::string_view block) {
  const size_t open_end = block.find('>');
  if (open_end == npos) return {};
  const std::string name = name_attr(block.substr(0, open_end + 1));
  if (name.empty()) return {};

  std::string out = "<tool_call><function=";
  out += name;
  out += '>';
  size_t pos = open_end + 1;
  for (size_t ps = block.find(kParamOpen, pos); ps != npos; ps = block.find(kParamOpen, pos)) {
    const size_t pgt = block.find('>', ps);
    if (pgt == npos) break;
    const std::string key = name_attr(block.substr(ps, pgt - ps + 1));
    const size_t pe = block.find(kParamClose, pgt + 1);
    if (pe == npos) break;
    out += "<parameter=";
    out += key;
    out += '>';
    out.append(block.substr(pgt + 1, pe - pgt - 1));
    out += "</parameter>";
    pos = pe + kParamClose.size();
  }
  out += "</function></tool_call>";
  return out;
}

// The generation prompt already supplied "<|start|>assistant" for the first recipient.
// Later messages supply the whole header. Keep the control tokens until after framing:
// "assistant to=..." inside a body is ordinary text, not a channel transition.
constexpr Literal kMuseMarkers[] = {
    {"<|start|>", kSpecial}, {"<|message|>", kSpecial}, {"<|eom|>", kSpecial}, {"<|eot|>", kSpecial},
};

class MuseParser final : public text::OutputParser {
 public:
  MuseParser(bool thinking, bool tools, const Value *schemas)
      : thinking_(thinking), tools_(tools), inner_(make_qwen3_parser(thinking, tools, schemas)) {}

  void feed(std::string_view text, std::vector<text::Delta> &out) override {
    lexer_.feed(text, [&](Lit k, std::string_view t) { consume(k, t, out); });
  }

  void finish(std::vector<text::Delta> &out) override {
    lexer_.finish([&](Lit k, std::string_view t) { consume(k, t, out); });
    // Do not flush a recipient cut off by the token limit as answer text.
    const auto h = py_strip(header_);
    if (channel_ == Channel::initial && !starts_with(h, "to=") && !starts_with(h, "assistant to="))
      inner_->feed(header_, out);
    if (channel_ == Channel::legacy && !buf_.empty()) inner_->feed(buf_, out);
    inner_->finish(out);
  }

  int tool_calls() const override { return inner_->tool_calls(); }
  bool tool_markup() const override { return inner_->tool_markup(); }

 private:
  enum class Channel { initial, header, self, visible, tool, ignore, legacy };

  void consume(Lit k, std::string_view t, std::vector<text::Delta> &out) {
    if (k == kSpecial) {
      if (t == "<|message|>") {
        if (channel_ != Channel::initial && channel_ != Channel::header) return;
        std::string_view h = py_strip(header_);
        if (starts_with(h, "assistant ")) h.remove_prefix(10);
        if (h == "to=self") channel_ = Channel::self;
        else if (h == "to=user" || h == "to=commentary") channel_ = Channel::visible;
        else if (starts_with(h, "to=") && tools_) channel_ = Channel::tool;
        else channel_ = Channel::ignore;
        first_ = true;
      } else {
        channel_ = Channel::header;
      }
      header_.clear();
      buf_.clear();  // never complete a truncated invocation using the next message
      return;
    }
    if (channel_ == Channel::ignore) return;
    if (channel_ == Channel::initial || channel_ == Channel::header) {
      header_.append(t);
      const std::string_view h = py_strip(header_);
      // Bound lookahead. A prefilled answer or a legacy response may have no header at all.
      if (h.size() <= 256 && header_.size() <= 512 &&
          (starts_with("to=", h) || starts_with(h, "to=") ||
           starts_with("assistant to=", h) || starts_with(h, "assistant to="))) return;
      channel_ = Channel::legacy;
      buf_.swap(header_);
      drain(out);
      return;
    }
    if (channel_ == Channel::self || channel_ == Channel::visible) {
      const bool self = channel_ == Channel::self;
      if (self && !thinking_) return;
      bool &seen = self ? seen_self_ : seen_visible_;
      std::string body;
      if (first_ && seen) body += '\n';
      body.append(t);
      out.push_back({self ? text::Delta::reasoning : text::Delta::content, std::move(body), 0});
      first_ = false;
      seen = true;
      return;
    }
    buf_.append(t);
    drain(out);
  }

  // Only complete invocations are meaningful in a tool channel. In particular,
  // the whitespace between ATEM tags must not end up in reasoning or content.
  void plain(std::string_view s, std::vector<text::Delta> &out) {
    if (channel_ == Channel::legacy) inner_->feed(s, out);
  }

  // Stream the text before any possible `<atem:` tag at once; keep only a trailing partial prefix of "<atem:" back
  // for the next chunk (a tag may straddle chunks). A complete `<atem:invoke>...</atem:invoke>` block is translated
  // to qwen3_xml when its close tag arrives; the wrapper tags are dropped wherever they land.
  void drain(std::vector<text::Delta> &out) {
    for (;;) {
      const size_t tag = buf_.find(kAtemPrefix);
      if (tag == npos) {
        const size_t max_keep = buf_.size() < kAtemPrefix.size() - 1 ? buf_.size() : kAtemPrefix.size() - 1;
        size_t keep = 0;
        for (size_t n = max_keep; n > 0; --n)
          if (buf_.compare(buf_.size() - n, n, kAtemPrefix, 0, n) == 0) { keep = n; break; }
        const size_t take = buf_.size() - keep;
        if (take > 0) {
          plain(std::string_view(buf_).substr(0, take), out);
          buf_.erase(0, take);
        }
        return;
      }
      if (tag > 0) {
        plain(std::string_view(buf_).substr(0, tag), out);
        buf_.erase(0, tag);
        continue;
      }
      // buf_ starts with "<atem:"
      if (buf_.compare(0, kInvokeOpen.size(), kInvokeOpen) == 0) {
        const size_t close = buf_.find(kInvokeClose);
        if (close == npos) return;  // an unfinished block waits for the next chunk
        std::string block = buf_.substr(0, close + kInvokeClose.size());
        std::string xml = to_qwen_xml(block);
        if (xml.empty()) plain(block, out);
        else inner_->feed(xml, out);
        buf_.erase(0, close + kInvokeClose.size());
        continue;
      }
      if (buf_.compare(0, kCallsOpen.size(), kCallsOpen) == 0) { buf_.erase(0, kCallsOpen.size()); continue; }
      if (buf_.compare(0, kCallsClose.size(), kCallsClose) == 0) { buf_.erase(0, kCallsClose.size()); continue; }
      // another atem tag (or a partial one): wait for its end; pass it through unchanged.
      const size_t gt = buf_.find('>');
      if (gt == npos) return;
      plain(std::string_view(buf_.data(), gt + 1), out);
      buf_.erase(0, gt + 1);
    }
  }

  Lexer lexer_{kMuseMarkers};
  Channel channel_ = Channel::initial;
  bool thinking_, tools_, first_ = true, seen_self_ = false, seen_visible_ = false;
  std::string header_;
  std::unique_ptr<text::OutputParser> inner_;
  std::string buf_;
};

}  // namespace

std::unique_ptr<text::OutputParser> make_muse_parser(bool thinking, bool tools, const Value *schemas) {
  return std::make_unique<MuseParser>(thinking, tools, schemas);
}

}  // namespace xenithium::text::chat::detail
