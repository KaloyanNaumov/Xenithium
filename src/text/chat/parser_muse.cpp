// Xenithium · Muse Glimmer's native tool-call parser.
//
// Muse was tuned on agentic ZCode trajectories and emits calls with ZCode's `atem` markup:
//   <atem:function_calls>
//     <atem:invoke name="WebFetch">
//       <atem:parameter name="url">https://...</atem:parameter>
//     </atem:invoke>
//   </atem:function_calls>
// Native recipient messages are routed first. A tool message is read here; a reply without headers has its ATEM
// invocations translated to qwen3_xml for that parser.
#include "chat_internal.hpp"

#include <algorithm>
#include <string>
#include <vector>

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

// The request's callable names: each function tool's name, and `ns.fn` for a function of a namespace tool (the
// template renders those namespaced).
std::vector<std::string> tool_names(const Value *schemas) {
  std::vector<std::string> names;
  if (!schemas || !schemas->is_array()) return names;
  const auto fn_name = [](const Value &t) -> const std::string * {
    const Value *fn = t.get_object("function");
    return fn ? fn->get_string("name") : t.get_string("name");
  };
  for (const auto &t : schemas->arr) {
    const std::string *type = t.get_string("type");
    if (type && *type == "namespace") {
      const std::string *ns = t.get_string("name");
      const Value *members = t.get_array("tools");
      if (ns && members)
        for (const auto &m : members->arr)
          if (const std::string *n = fn_name(m); n && !n->empty()) names.push_back(*ns + "." + *n);
      continue;
    }
    if (const std::string *n = fn_name(t); n && !n->empty()) names.push_back(*n);
  }
  return names;
}

// The template's call examples are all namespaced (`tool.function`), so for a plain function tool Muse sometimes
// invents a namespace: `bash.bash`, `functions.bash`. A name the request does not offer whose part after the last
// '.' is a plain tool it does offer is that tool (that part has no '.', so it can only match a plain tool). Offered
// names (namespaced ones too) are kept as they are.
std::string resolve_name(std::string name, const std::vector<std::string> &names) {
  if (names.empty() || std::ranges::find(names, name) != names.end()) return name;
  const size_t dot = name.rfind('.');
  if (dot == npos || dot + 1 >= name.size()) return name;
  std::string tail = name.substr(dot + 1);
  return std::ranges::find(names, tail) != names.end() ? tail : name;
}

// A name as the template writes it in an attribute (esc_attr).
std::string unescaped(std::string s) {
  constexpr std::pair<std::string_view, std::string_view> kEntities[] = {
      {"&lt;", "<"}, {"&gt;", ">"}, {"&quot;", "\""}, {"&#39;", "'"}, {"&amp;", "&"}};  // &amp; last
  for (const auto &[from, to] : kEntities)
    for (size_t i = s.find(from); i != npos; i = s.find(from, i + to.size())) s.replace(i, from.size(), to);
  return s;
}

// One `<atem:invoke ...>...</atem:invoke>` block -> qwen3_xml for the inner parser.
std::string to_qwen_xml(std::string_view block, const std::vector<std::string> &names) {
  const size_t open_end = block.find('>');
  if (open_end == npos) return {};
  // not unescaped here: the name goes into qwen3_xml markup, where a decoded '>' would end the tag
  const std::string name = resolve_name(name_attr(block.substr(0, open_end + 1)), names);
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
      : thinking_(thinking), tools_(tools), names_(tool_names(schemas)), schemas_(schemas), inner_(make_qwen3_parser(thinking, tools, schemas)) {}

  void feed(std::string_view text, std::vector<text::Delta> &out) override {
    lexer_.feed(text, [&](Lit k, std::string_view t) { consume(k, t, out); });
  }

  void cut() override { cut_ = true; }

  void finish(std::vector<text::Delta> &out) override {
    lexer_.finish([&](Lit k, std::string_view t) { consume(k, t, out); });
    if (channel_ == Channel::tool) read_calls(false, out);
    // Do not flush a recipient cut off by the token limit as answer text.
    const auto h = py_strip(header_);
    if (channel_ == Channel::initial && !starts_with(h, "to=") && !starts_with(h, "assistant to="))
      feed_inner(header_, out);
    if (channel_ == Channel::legacy && !buf_.empty()) feed_inner(buf_, out);
    const size_t from = out.size();
    inner_->finish(out);
    renumber(from, out);
  }

  int tool_calls() const override { return inner_->tool_calls() + calls_; }
  bool tool_markup() const override { return calls_ > 0 || inner_->tool_markup(); }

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
        if (channel_ == Channel::tool) read_calls(true, out);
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
    if (channel_ == Channel::legacy) drain(out);  // a tool message is read when it is complete
  }

  void feed_inner(std::string_view s, std::vector<text::Delta> &out) {
    const size_t from = out.size();
    inner_->feed(s, out);
    renumber(from, out);
  }
  void renumber(size_t from, std::vector<text::Delta> &out) const {  // inner_ counts its own calls only
    for (size_t i = from; i < out.size(); ++i)
      if (out[i].kind == text::Delta::tool_start || out[i].kind == text::Delta::tool_args) out[i].index += calls_;
  }

  // ---- a tool message (buf_). Only complete invocations count; other text there is dropped. A value is raw text and
  // the markup has no escape for its own tags, so a file about this format holds whole calls: a value ends at the
  // "</atem:parameter>" the rest of the call follows, not at the first one.
  const Value *function(std::string_view name) const {
    if (schemas_ && schemas_->is_array())
      for (const Value &t : schemas_->arr)
        if (const Value *f = t.get_object("function"))
          if (const std::string *n = f->get_string("name"); n && *n == name) return f;
    return nullptr;
  }
  static const Value *declared(const Value *function, std::string_view key) {
    const Value *p = function ? function->get_object("parameters") : nullptr;
    const Value *props = p ? p->get_object("properties") : nullptr;
    return props ? props->get(key) : nullptr;
  }
  // A value as written, except a single line that stands on a line of its own ("\nOslo\n") and one of a fixed set of
  // strings with a line break on either side: those lose the line breaks.
  static std::string_view value_of(std::string_view v, const Value *schema) {
    std::string_view line = v;
    if (starts_with(line, "\n")) line.remove_prefix(1);
    if (ends_with(line, "\n")) line.remove_suffix(1);
    if (line.size() == v.size()) return v;
    if (v.size() - line.size() == 2 && !line.empty() && line.find('\n') == npos) return line;
    const Value *choices = schema && schema->is_object() ? schema->get_array("enum") : nullptr;
    const auto offered = [&](std::string_view x) {
      for (const Value &c : choices->arr)
        if (c.is_string() && c.str == x) return true;
      return false;
    };
    return choices && !offered(v) && offered(line) ? line : v;
  }
  static std::string tag_name(std::string_view s, size_t at) {
    const size_t gt = s.find('>', at);
    return gt == npos ? std::string() : unescaped(name_attr(s.substr(at, gt - at + 1)));
  }
  // A tool the request offers (a function tool, or `ns.fn` of a namespace tool), after resolve_name.
  bool offered(const std::string &name) const { return std::ranges::find(names_, resolve_name(name, names_)) != names_.end(); }
  // After an "</atem:invoke>": only the wrapper's end, then the message's end or a call to an offered tool.
  bool call_ends(std::string_view s, size_t i) const {
    for (const std::string_view wrapper : {kCallsClose, kCallsOpen})
      if (i = skip_space(s, i); starts_with(s.substr(i), wrapper)) i += wrapper.size();
    i = skip_space(s, i);
    if (i == s.size() || (cut_ && starts_with(kCallsClose, s.substr(i)))) return true;
    return starts_with(s.substr(i), kInvokeOpen) && offered(tag_name(s, i));
  }
  // From the "<atem:parameter" at i: only parameters without markup in their values, then the call's end. Else where it stops.
  bool only_parameters(std::string_view s, size_t i, size_t &stop) const {
    for (;;) {
      const size_t gt = s.find('>', i), tag = gt == npos ? npos : s.find("atem:", gt);
      stop = tag == npos ? s.size() : tag;
      if (tag == npos || tag < 2 || !starts_with(s.substr(tag - 2), kParamClose)) return false;
      i = skip_space(s, tag - 2 + kParamClose.size());
      if (starts_with(s.substr(i), kInvokeClose)) return call_ends(s, i + kInvokeClose.size());
      if (!starts_with(s.substr(i), kParamOpen)) return false;
    }
  }
  // Where the value of `key` that starts at `from` ends. ended: the message is complete.
  size_t value_end(std::string_view s, size_t from, std::string_view key, const Value &args, const Value *fn, bool ended) const {
    const size_t quote = s.find(kAtemPrefix, from);  // markup in the value: from there on a closing tag may be quoted
    size_t last = npos, open = s.find(kParamOpen, from), stop = 0;
    long quoted = 0;  // parameters opened in the value and not closed: a closing tag then belongs to the quoted call
    for (size_t c = s.find(kParamClose, from); c != npos; c = s.find(kParamClose, c + 1), --quoted) {
      for (; open < c; open = s.find(kParamOpen, open + 1)) quoted = std::max(quoted, 0L) + 1;
      const size_t next = skip_space(s, c + kParamClose.size());
      const std::string_view rest = s.substr(next);
      if (starts_with(rest, kParamOpen)) {
        if (c < quote) return c;
        const std::string other = tag_name(s, next);
        if (other == key || args.get(other)) continue;
        if (declared(fn, other) || (quoted <= 0 && next >= stop && only_parameters(s, next, stop))) return c;
      } else if (starts_with(rest, kInvokeClose)) {
        if (c < quote || ((!cut_ || quoted <= 0) && call_ends(s, next + kInvokeClose.size()))) return c;
        last = c;
      }
    }
    return ended ? last : npos;
  }
  void read_calls(bool ended, std::vector<text::Delta> &out) {
    const std::string_view s = buf_;
    const size_t closed = s.rfind(kParamClose);  // no value ends after it
    size_t pos = 0, invoke_close = 0;  // the call's "</atem:invoke>", found once and kept while pos stays before it
    for (size_t at = s.find(kInvokeOpen); at != npos; at = s.find(kInvokeOpen, pos)) {
      const size_t gt = s.find('>', at);
      if (gt == npos) return;
      pos = gt + 1;
      const std::string name = resolve_name(tag_name(s, at), names_);
      if (name.empty()) continue;
      const Value *fn = function(name);
      Value args = Value::object();
      for (;;) {
        if (invoke_close < pos) invoke_close = s.find(kInvokeClose, pos);
        if (invoke_close == npos) return;  // cut off
        const size_t p = s.substr(0, invoke_close).find(kParamOpen, pos);
        if (p == npos) {
          pos = invoke_close + kInvokeClose.size();
          break;
        }
        const size_t from = s.find('>', p);
        if (from == npos) return;
        const std::string key = tag_name(s, p);
        if (closed == npos || closed < from) {
          // a complete call whose last value was never closed: the call without that value (the client can say what is missing)
          if (cut_) return;
          pos = invoke_close + kInvokeClose.size();
          break;
        }
        const size_t end = value_end(s, from + 1, key, args, fn, ended);
        if (end == npos) return;
        args.set(key, Value::string(value_of(s.substr(from + 1, end - from - 1), declared(fn, key))));
        pos = end + kParamClose.size();
      }
      fix_arg_types(args, schemas_, name);
      const int index = tool_calls();
      out.push_back({text::Delta::tool_start, name, index});
      out.push_back({text::Delta::tool_args, json::dump(args, json::Style::python), index});
      ++calls_;
    }
  }

  // ---- a reply without message headers (Channel::legacy)
  void plain(std::string_view s, std::vector<text::Delta> &out) { feed_inner(s, out); }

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
        std::string xml = to_qwen_xml(block, names_);
        if (xml.empty()) plain(block, out);
        else feed_inner(xml, out);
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
  bool cut_ = false;    // the reply stopped at its token limit
  int calls_ = 0;       // calls read from tool messages (inner_ counts the others)
  std::string header_;
  std::vector<std::string> names_;  // the request's tool names (resolve_name)
  const Value *schemas_;
  std::unique_ptr<text::OutputParser> inner_;
  std::string buf_;
};

}  // namespace

std::unique_ptr<text::OutputParser> make_muse_parser(bool thinking, bool tools, const Value *schemas) {
  return std::make_unique<MuseParser>(thinking, tools, schemas);
}

}  // namespace xenithium::text::chat::detail
