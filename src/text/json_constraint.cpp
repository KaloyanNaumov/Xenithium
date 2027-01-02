// Changed in 2026 by nxtlvltech for an unofficial Qwen4-35B-A3B / Arc Pro B70 port (not upstream; see NOTICE, CHANGES.md).
#include "xenithium/text/json_constraint.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <climits>
#include <cstring>
#include <map>
#include <mutex>
#include <span>
#include <tuple>
#include <unordered_map>

#include "xenithium/text/json_regex.hpp"
#include "xenithium/text/unicode.hpp"

namespace xenithium::text {

namespace {

constexpr int kMaxDepth = 24;  // frames per configuration (nesting)
constexpr int kMaxWs = 32;  // whitespace bytes per run
constexpr int kMaxNumDigits = 24;  // digits per number part
constexpr size_t kMaxNodes = 50000;  // compiled nodes per schema
constexpr int kMaxLits = 64;  // literals per enum / const set, properties per object
constexpr size_t kMaxAlternatives = 256;  // schemas per anyOf / oneOf
// Live configurations of a state: one per alternative until the bytes tell them apart, so nested anyOf lists multiply
// (20 objects x 20 names = 400). A state that needs more fails the constraint (ConfigSet::overflowed).
constexpr size_t kMaxConfigs = 1024;
constexpr size_t kMaxUnionSteps = 10000000;  // the work of opening a schema's unions (Compiler::open_unions)
constexpr size_t kMaxMasks = 2048;  // cached states per spec (~31 KB each at 248K tokens)
constexpr size_t kMaxSchemaRegexStates = 16384;  // all of a schema's pattern DFAs (1 KB each state: 16 MB at most)
constexpr size_t kMaxPatterns = 128;  // distinct patterns per schema
// all of a schema's pattern work: compiles (json_regex.hpp's units), the escape tables, and the length tables of a
// pattern with minLength / maxLength (states x maxLength); about 0.4 s at most
constexpr int64_t kSchemaRegexWork = 40000000;
// One mask's work: a configuration fed one byte of the vocabulary's trie costs one. About a second, where a request's
// matching time ends too (core::MatchBudget); that bound is read between masks, and the step waits for every mask.
constexpr int64_t kMaxMaskWork = 8000000;

// ---------------------------------------------------------------- the compiled schema

enum class K : uint8_t { object, array, string, number, integer, literals, union_ };

struct Prop {
  std::string name;
  int node = 0;
  bool required = false;
};

struct Node {
  K k = K::union_;
  // object
  std::vector<Prop> props;
  int additional = -1;  // node of additional property values; -1 = none allowed
  // array
  int items = -1;
  int64_t min_items = 0, max_items = -1;
  // string
  int64_t min_len = 0, max_len = -1;
  int re = -1;  // "pattern": its DFA in Grammar::pats
  // pattern with length bounds, so a string can never reach a state no allowed length can finish from (shared by the
  // nodes with the same pattern and bounds)
  struct LenTab {
    std::vector<uint64_t> fits;  // with maxLength: bit [state * (max_len + 1) + chars so far] = a match can end in bounds
    std::vector<int32_t> longest;  // minLength only: per state, the most characters a match can still add (INT32_MAX: any)
    std::vector<int32_t> run_start, run_end;  // with maxLength: the lengths around each one at which `fits` is the same for every state
  };
  std::shared_ptr<const LenTab> len;
  // literals: raw bytes each (JSON text, or a guided_choice's text)
  std::vector<std::string> lits;
  // union
  std::vector<int> branches;  // after open_unions: distinct nodes that are no unions
};

bool is_ws(uint8_t b) { return b == ' ' || b == '\n' || b == '\t' || b == '\r'; }

// May a string of node n in pattern state s, with `chars` characters so far, still end as a match within its length
// bounds? (Without bounds every state can: the DFA keeps only states a match can follow.)
bool fits(const Node &n, int32_t s, int64_t chars) {
  if (!n.len) return true;
  if (!n.len->fits.empty()) {
    const size_t i = static_cast<size_t>(s) * static_cast<size_t>(n.max_len + 1) + static_cast<size_t>(chars);
    return (n.len->fits[i >> 6] >> (i & 63)) & 1;
  }
  if (!n.len->longest.empty()) {
    const int32_t l = n.len->longest[static_cast<size_t>(s)];
    return l == INT32_MAX || (l >= 0 && l >= n.min_len - chars);
  }
  return true;
}

// A pattern's DFA and what the constraint needs besides it.
struct Pat {
  RegexDfa d;
  std::vector<int8_t> pend;  // per state: the UTF-8 continuation bytes still due (0 = between characters)
  std::vector<std::vector<int32_t>> bmp;  // per state: the states one BMP character (what \uXXXX writes) reaches; none mid-character
};

void pat_tables(Pat &p, int64_t &work) {
  const RegexDfa &d = p.d;
  const size_t n = d.states();
  p.pend.assign(n, -1);
  std::vector<int32_t> st{d.start};
  p.pend[static_cast<size_t>(d.start)] = 0;
  while (!st.empty()) {
    const int32_t s = st.back();
    st.pop_back();
    const int8_t k = p.pend[static_cast<size_t>(s)];
    for (int b = 0; b < 256; ++b) {
      const int32_t t = d.step(s, static_cast<uint8_t>(b));
      if (t < 0 || p.pend[static_cast<size_t>(t)] >= 0) continue;
      p.pend[static_cast<size_t>(t)] = static_cast<int8_t>((b & 0xC0) == 0x80 ? k - 1 : b >= 0xF0 ? 3 : b >= 0xE0 ? 2 : b >= 0xC0 ? 1 : 0);
      st.push_back(t);
    }
  }
  work -= static_cast<int64_t>(n) * 256;
  p.bmp.assign(n, {});
  auto uniq = [](auto &v) {
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
  };
  for (size_t si = 0; si < n; ++si) {
    if (p.pend[si] != 0) continue;
    const int32_t s = static_cast<int32_t>(si);
    std::vector<int32_t> &out = p.bmp[si];
    std::vector<int32_t> one;  // after a lead byte or two: one continuation byte (80-BF) left
    std::vector<std::tuple<int32_t, int, int>> two;  // after a 3-byte lead: the second byte's range, then one more
    for (int b = 0; b < 0x80; ++b)
      if (const int32_t t = d.step(s, static_cast<uint8_t>(b)); t >= 0) out.push_back(t);
    for (int b = 0xC2; b <= 0xDF; ++b)
      if (const int32_t t = d.step(s, static_cast<uint8_t>(b)); t >= 0) one.push_back(t);
    for (int b = 0xE0; b <= 0xEF; ++b)  // E0: A0-BF (no overlong), ED: 80-9F (no surrogates)
      if (const int32_t t = d.step(s, static_cast<uint8_t>(b)); t >= 0) two.push_back({t, b == 0xE0 ? 0xA0 : 0x80, b == 0xED ? 0x9F : 0xBF});
    uniq(two);
    for (const auto &[t, lo, hi] : two)
      for (int c = lo; c <= hi; ++c)
        if (const int32_t u = d.step(t, static_cast<uint8_t>(c)); u >= 0) one.push_back(u);
    uniq(one);
    for (int32_t t : one)
      for (int c = 0x80; c <= 0xBF; ++c)
        if (const int32_t u = d.step(t, static_cast<uint8_t>(c)); u >= 0) out.push_back(u);
    uniq(out);
    work -= 0xC0 + static_cast<int64_t>(two.size() + one.size()) * 64;
  }
}

class Compiler {
 public:
  explicit Compiler(const json::Value &root) : root_(root) {
    // fixed nodes: 0 any, 1 any object, 2 any array, 3 any string, 4 any number, 5 true/false/null
    nodes_.resize(6);
    nodes_[1].k = K::object;
    nodes_[1].additional = 0;
    nodes_[2].k = K::array;
    nodes_[2].items = 0;
    nodes_[3].k = K::string;
    nodes_[4].k = K::number;
    nodes_[5].k = K::literals;
    nodes_[5].lits = {"true", "false", "null"};
    nodes_[0].k = K::union_;
    nodes_[0].branches = {1, 2, 3, 4, 5};
  }
  std::vector<Node> nodes_;
  std::vector<Pat> pats_;  // the patterns (Node::re), one per distinct text
  std::string err;

  int add(Node n) {
    if (nodes_.size() >= kMaxNodes) return fail("the schema is too large (an object's properties count once per anyOf / oneOf alternative beside them)");
    nodes_.push_back(std::move(n));
    return static_cast<int>(nodes_.size()) - 1;
  }

  // pat: a pattern from an enclosing anyOf / oneOf / allOf (the same value: its strings must match it too), -1 = none
  int compile(const json::Value &s, int depth, int pat = -1) {
    if (!err.empty()) return 0;
    if (depth > kMaxDepth) return fail("the schema nests deeper than " + std::to_string(kMaxDepth));
    if (s.is_bool()) {
      if (!s.b) return fail("a false schema matches nothing");
      return pat >= 0 ? patterned_any(s, depth, pat) : 0;
    }
    if (!s.is_object()) return fail("a schema must be an object or a boolean");
    for (const char *k : {"patternProperties", "prefixItems", "not", "if", "then", "else"})
      if (s.get(k)) return fail(std::string("the schema keyword '") + k + "' is not supported");
    if (const std::string *ref = s.get_string("$ref")) {
      if (pat >= 0 || s.get("pattern")) return fail("pattern next to $ref (or around one, through anyOf / oneOf / allOf) is not supported");
      return compile_ref(*ref, depth);
    }
    if (const json::Value *pv = s.get("pattern")) {
      const int own = pattern(*pv);
      if (own < 0) return 0;
      if (pat >= 0 && own != pat)
        return fail("two different patterns on one string (one next to anyOf / oneOf / allOf, one in a branch) are not supported");
      pat = own;
    }
    // const / enum with a pattern: a string value must match it too (other types are not strings: kept)
    const RegexDfa *pd = pat >= 0 ? &pats_[static_cast<size_t>(pat)].d : nullptr;
    if (const json::Value *c = s.get("const")) {
      if (pd && c->is_string() && !regex_matches(*pd, c->str)) return fail("const does not match the schema's pattern");
      Node n;
      n.k = K::literals;
      n.lits.push_back(json::dump(*c));
      return add(std::move(n));
    }
    if (const json::Value *e = s.get_array("enum")) {
      if (e->arr.empty()) return fail("an empty enum matches nothing");
      if (e->arr.size() > kMaxLits) return fail("enum has more than " + std::to_string(kMaxLits) + " values");
      Node n;
      n.k = K::literals;
      for (const auto &v : e->arr)
        if (!pd || !v.is_string() || regex_matches(*pd, v.str)) n.lits.push_back(json::dump(v));
      if (n.lits.empty()) return fail("no enum value matches the schema's pattern");
      return add(std::move(n));
    }
    for (const char *k : {"anyOf", "oneOf"})
      if (const json::Value *a = s.get_array(k)) {
        if (a->arr.empty()) return fail(std::string(k) + " is empty");
        if (a->arr.size() > kMaxAlternatives)
          return fail(std::string(k) + " has " + std::to_string(a->arr.size()) + " alternatives, at most " + std::to_string(kMaxAlternatives) +
                      " (a forced tool call has one per tool: send fewer tools)");
        Node n;
        n.k = K::union_;
        const bool object_rules = s.get("properties") || s.get("required") || s.get("additionalProperties");
        for (const auto &b : a->arr) n.branches.push_back(object_rules ? compile(with_branch(s, k, b), depth + 1, pat) : compile(b, depth + 1, pat));
        return add(std::move(n));
      }
    if (const json::Value *a = s.get_array("allOf")) {
      if (a->arr.size() != 1) return fail("allOf with more than one schema is not supported");
      return compile(a->arr[0], depth + 1, pat);
    }
    const json::Value *t = s.get("type");
    if (!t) {
      if (s.get("properties") || s.get("additionalProperties") || s.get("required")) return compile_typed(s, "object", depth);
      if (s.get("items")) return compile_typed(s, "array", depth);
      if (pat >= 0) return patterned_any(s, depth, pat);
      return 0;  // no constraint: any value
    }
    if (t->is_string()) return compile_typed(s, t->str, depth, pat);
    if (t->is_array()) {
      if (t->arr.empty()) return fail("an empty type list matches nothing");
      Node n;
      n.k = K::union_;
      for (const auto &x : t->arr) {
        if (!x.is_string()) return fail("type must be a string or a list of strings");
        n.branches.push_back(compile_typed(s, x.str, depth, pat));
      }
      return add(std::move(n));
    }
    return fail("type must be a string or a list of strings");
  }

  // Refuses a schema that is its own alternative with no value in between ({"$ref": "#"}): Grammar::start_value follows
  // unions until a value starts, and would follow this one forever.
  void refuse_endless_unions() {
    enum class Visit : uint8_t { none, open, closed };
    std::vector<Visit> seen(nodes_.size(), Visit::none);
    const auto endless = [&](const auto &self, int id) -> bool {
      Visit &v = seen[static_cast<size_t>(id)];
      if (v != Visit::none) return v == Visit::open;
      v = Visit::open;
      const bool found = std::ranges::any_of(nodes_[static_cast<size_t>(id)].branches, [&](int b) { return self(self, b); });
      v = Visit::closed;
      return found;
    };
    for (int id = 0; id < static_cast<int>(nodes_.size()); ++id)
      if (endless(endless, id)) {
        fail("a $ref leads back to itself without a value in between");
        return;
      }
  }

  // Every union's branches as the distinct nodes it stands for, unions in unions ($ref among them) opened. A value then
  // starts one configuration per node; without this, a union reached on several paths is followed once per path, and
  // nested lists over shared $defs multiply. After refuse_endless_unions.
  void open_unions() {
    std::vector<std::vector<int>> flat(nodes_.size());
    std::vector<size_t> seen(nodes_.size(), nodes_.size());  // the union that met the node last
    size_t steps = 0;
    for (size_t u = 0; u < nodes_.size(); ++u) {
      if (nodes_[u].k != K::union_) continue;
      std::vector<int> todo{static_cast<int>(u)};
      while (!todo.empty()) {
        if (++steps > kMaxUnionSteps) {
          fail("the schema's anyOf / oneOf are too many to open");
          return;
        }
        const int at = todo.back();
        todo.pop_back();
        const Node &n = nodes_[static_cast<size_t>(at)];
        if (n.k != K::union_) {
          flat[u].push_back(at);
          continue;
        }
        for (size_t i = n.branches.size(); i-- > 0;)  // (a stack: the first branch is opened first)
          if (const int b = n.branches[i]; seen[static_cast<size_t>(b)] != u) seen[static_cast<size_t>(b)] = u, todo.push_back(b);
      }
      if (flat[u].size() > kMaxConfigs) {  // a value of it could never start
        fail("nested anyOf / oneOf with more than " + std::to_string(kMaxConfigs) + " alternatives");
        return;
      }
    }
    for (size_t u = 0; u < nodes_.size(); ++u)
      if (nodes_[u].k == K::union_) nodes_[u].branches = std::move(flat[u]);
  }

 private:
  const json::Value &root_;
  std::map<std::string, int> refs_;
  std::map<std::string, int> pat_ids_;  // pattern text -> pats_ index
  std::map<std::tuple<int, int64_t, int64_t>, std::shared_ptr<const Node::LenTab>> len_tabs_;  // (pattern, minLength, maxLength)
  size_t re_states_ = 0;
  int64_t work_ = kSchemaRegexWork;

  // pats_'s index for a "pattern" value, compiled once per schema; -1 = refused (err says why)
  int pattern(const json::Value &pv) {
    if (!pv.is_string()) return fail("pattern must be a string"), -1;
    if (const auto it = pat_ids_.find(pv.str); it != pat_ids_.end()) return it->second;
    if (pats_.size() >= kMaxPatterns) return fail("the schema has more than " + std::to_string(kMaxPatterns) + " different patterns"), -1;
    Pat p;
    std::string e;
    if (!compile_regex(pv.str, p.d, e, &work_)) return fail(e), -1;
    re_states_ += p.d.states();
    if (re_states_ > kMaxSchemaRegexStates)
      return fail("the schema's patterns need more than " + std::to_string(kMaxSchemaRegexStates) + " states together"), -1;
    pat_tables(p, work_);
    if (work_ < 0) return fail("the schema's patterns are too complex to compile together (more than the work budget)"), -1;
    pats_.push_back(std::move(p));
    return pat_ids_[pv.str] = static_cast<int>(pats_.size()) - 1;
  }

  // any value; a string must match pattern pat (and s's minLength / maxLength)
  int patterned_any(const json::Value &s, int depth, int pat) {
    Node n;
    n.k = K::union_;
    n.branches = {1, 2, compile_typed(s, "string", depth, pat), 4, 5};
    return add(std::move(n));
  }

  // A string node with a pattern and length bounds: the tables that keep it from a state no allowed length can finish
  // from (a match must also have a length in bounds). Characters count as the string's do: a UTF-8 lead byte (or an
  // escape) is one, continuation bytes none.
  bool length_tables(Node &n) {
    auto &memo = len_tabs_[{n.re, n.min_len, n.max_len}];
    if (memo) {  // the same pattern and bounds: the same tables (its start was checked when they were built)
      n.len = memo;
      return true;
    }
    auto tab = std::make_shared<Node::LenTab>();
    const Pat &p = pats_[static_cast<size_t>(n.re)];
    const RegexDfa &d = p.d;
    const size_t N = d.states();
    std::vector<std::vector<int32_t>> succ(N);
    int64_t edges = 0;
    for (size_t s = 0; s < N; ++s) {
      for (int b = 0; b < 256; ++b)
        if (const int32_t t = d.step(static_cast<int32_t>(s), static_cast<uint8_t>(b)); t >= 0) succ[s].push_back(t);
      std::sort(succ[s].begin(), succ[s].end());
      succ[s].erase(std::unique(succ[s].begin(), succ[s].end()), succ[s].end());
      edges += static_cast<int64_t>(succ[s].size());
    }
    work_ -= static_cast<int64_t>(N) * 256;
    if (n.max_len >= 0) {
      // has[L][s]: a match can end exactly L characters on from s; one layer at a time, states with continuation
      // bytes due after those they lead to (those steps add no character, so they stay in the layer)
      const size_t W = static_cast<size_t>(n.max_len) + 1;
      work_ -= (edges + static_cast<int64_t>(N)) * static_cast<int64_t>(W) * 2;
      if (work_ < 0) return fail("a pattern with maxLength " + std::to_string(n.max_len) + ": too much work to bound its lengths (a smaller maxLength or a simpler pattern fits)"), false;
      std::vector<int32_t> order(N);
      for (size_t i = 0; i < N; ++i) order[i] = static_cast<int32_t>(i);
      std::stable_sort(order.begin(), order.end(), [&](int32_t x, int32_t y) { return p.pend[static_cast<size_t>(x)] < p.pend[static_cast<size_t>(y)]; });
      std::vector<uint64_t> has((N * W + 63) / 64, 0);
      auto bit = [&](size_t s, size_t L) { return (has[(s * W + L) >> 6] >> ((s * W + L) & 63)) & 1; };
      for (size_t L = 0; L < W; ++L)
        for (int32_t s : order) {
          bool v = L == 0 && d.accept[static_cast<size_t>(s)];
          const bool boundary = p.pend[static_cast<size_t>(s)] <= 0;
          for (size_t k = 0; !v && k < succ[static_cast<size_t>(s)].size(); ++k) {
            const auto t = static_cast<size_t>(succ[static_cast<size_t>(s)][k]);
            v = boundary ? L > 0 && bit(t, L - 1) : bit(t, L);
          }
          if (v) has[(static_cast<size_t>(s) * W + L) >> 6] |= 1ull << ((static_cast<size_t>(s) * W + L) & 63);
        }
      // fits(s, a): some L with min_len <= a + L <= max_len
      tab->fits.assign((N * W + 63) / 64, 0);
      std::vector<int32_t> pre(W + 1);
      for (size_t s = 0; s < N; ++s) {
        for (size_t L = 0; L < W; ++L) pre[L + 1] = pre[L] + static_cast<int32_t>(bit(s, L));
        for (size_t a = 0; a < W; ++a) {
          const size_t lo = n.min_len > static_cast<int64_t>(a) ? static_cast<size_t>(n.min_len) - a : 0, hi = W - 1 - a;
          if (lo <= hi && pre[hi + 1] > pre[lo]) tab->fits[(s * W + a) >> 6] |= 1ull << ((s * W + a) & 63);
        }
      }
      // the runs of lengths with the same column of `fits` (minLength starts a run of its own: the string may end from there)
      auto fit = [&](size_t s, size_t a) { return (tab->fits[(s * W + a) >> 6] >> ((s * W + a) & 63)) & 1; };
      tab->run_start.assign(W, 0);
      tab->run_end.assign(W, 0);
      for (size_t a = 1; a < W; ++a) {
        bool same = static_cast<int64_t>(a) != n.min_len;
        for (size_t s = 0; same && s < N; ++s) same = fit(s, a) == fit(s, a - 1);
        tab->run_start[a] = same ? tab->run_start[a - 1] : static_cast<int32_t>(a);
      }
      for (size_t a = W; a-- > 0;) tab->run_end[a] = a + 1 < W && tab->run_start[a + 1] == tab->run_start[a] ? tab->run_end[a + 1] : static_cast<int32_t>(a);
    } else {
      // the longest completion, in characters: no limit from a state that reaches a cycle (every state is live, and a
      // cycle adds at least one character); else the longest path through the DAG (an iterative DFS)
      tab->longest.assign(N, -1);
      std::vector<uint8_t> color(N, 0);  // 1 = on the stack, 2 = done
      struct It {
        int32_t s;
        size_t k;
      };
      std::vector<It> st;
      auto open = [&](int32_t s) {
        color[static_cast<size_t>(s)] = 1;
        tab->longest[static_cast<size_t>(s)] = d.accept[static_cast<size_t>(s)] ? 0 : -1;
        st.push_back({s, 0});
      };
      auto merge = [&](int32_t s, int32_t t) {
        int32_t &v = tab->longest[static_cast<size_t>(s)];
        const int32_t w = tab->longest[static_cast<size_t>(t)];
        if (w < 0) return;
        const int32_t c = p.pend[static_cast<size_t>(s)] <= 0 ? 1 : 0;
        v = std::max<int32_t>(v, w == INT32_MAX ? INT32_MAX : static_cast<int32_t>(std::min<int64_t>(int64_t{w} + c, INT32_MAX - 1)));
      };
      if (N) open(d.start);
      while (!st.empty()) {
        It &it = st.back();
        const auto &sc = succ[static_cast<size_t>(it.s)];
        if (it.k == sc.size()) {
          color[static_cast<size_t>(it.s)] = 2;
          const int32_t done = it.s;
          st.pop_back();
          if (!st.empty()) merge(st.back().s, done);
          continue;
        }
        const int32_t t = sc[it.k++];
        if (color[static_cast<size_t>(t)] == 1) tab->longest[static_cast<size_t>(it.s)] = INT32_MAX;  // a cycle
        else if (color[static_cast<size_t>(t)] == 2) merge(it.s, t);
        else open(t);
      }
    }
    if (work_ < 0) return fail("the schema's patterns are too complex to compile together (more than the work budget)"), false;
    n.len = memo = std::move(tab);
    if (!fits(n, d.start, 0)) return fail("no string matches both the pattern and minLength / maxLength"), false;
    return true;
  }

  int fail(const std::string &m) {
    if (err.empty()) err = m;
    return 0;
  }

  // An object schema with anyOf / oneOf beside its own properties, for one branch: both hold, so the branch's properties
  // and required names join the schema's. A property both describe takes the branch's description (a variant's tag).
  json::Value with_branch(const json::Value &s, const std::string &keyword, const json::Value &branch) {
    const json::Value *b = &branch;
    for (int hops = 0; b && b->is_object() && b->get_string("$ref"); ++hops) b = hops < kMaxDepth ? resolve(*b->get_string("$ref")) : nullptr;
    json::Value out = s;
    out.erase(keyword);
    if (b && b->is_bool() && b->b) return out;
    if (!b || !b->is_object()) return fail(keyword + " next to properties: a branch is not an object schema"), out;
    for (const auto &[key, rule] : b->obj) {
      json::Value *had = out.get(key);
      if (key == "properties" && had && had->is_object() && rule.is_object()) {
        for (const auto &[name, sub] : rule.obj) had->set(name, sub);
      } else if (key == "required" && had && had->is_array() && rule.is_array()) {
        for (const auto &x : rule.arr)
          if (std::none_of(had->arr.begin(), had->arr.end(), [&](const json::Value &h) { return h.str == x.str; })) had->push(x);
      } else if (key == "additionalProperties" && had && had->is_bool() && !had->b) {
        // stays false
      } else if (had && key != "title" && key != "description" && !(key == "additionalProperties" && rule.is_bool() && !rule.b) && json::dump(*had) != json::dump(rule)) {
        return fail(keyword + " next to properties: a branch has another '" + key + "'"), out;
      } else {
        out.set(key, rule);
      }
    }
    return out;
  }

  // What a "$ref" names, or null.
  const json::Value *resolve(const std::string &ref) const {
    if (ref == "#") return &root_;
    for (const std::string defs : {"$defs", "definitions"})
      if (const std::string head = "#/" + defs + "/"; ref.rfind(head, 0) == 0)
        if (const json::Value *d = root_.get_object(defs)) return d->get(ref.substr(head.size()));
    return nullptr;
  }

  int compile_ref(const std::string &ref, int depth) {
    if (const auto it = refs_.find(ref); it != refs_.end()) return it->second;
    const json::Value *v = resolve(ref);
    if (!v) return fail("$ref '" + ref + "' does not resolve (only #, #/$defs/X and #/definitions/X)");
    // a placeholder first, so a recursive reference resolves to this node
    const int id = add(Node{});
    refs_[ref] = id;
    const int body = compile(*v, depth + 1);
    Node n;
    n.k = K::union_;
    n.branches = {body};
    nodes_[static_cast<size_t>(id)] = std::move(n);
    return id;
  }

  static int64_t int_of(const json::Value *v, int64_t dflt) { return v && v->is_number() ? static_cast<int64_t>(v->num) : dflt; }

  int compile_typed(const json::Value &s, const std::string &type, int depth, int pat = -1) {
    Node n;
    if (type == "object") {
      n.k = K::object;
      const json::Value *props = s.get_object("properties");
      std::vector<std::string> req;
      if (const json::Value *r = s.get_array("required"))
        for (const auto &x : r->arr)
          if (x.is_string()) req.push_back(x.str);
      if (props) {
        if (props->obj.size() > kMaxLits) return fail("an object has more than " + std::to_string(kMaxLits) + " properties");
        for (const auto &[name, sub] : props->obj) {
          std::string esc;
          json::write_string(name, esc);
          if (esc.size() != name.size() + 2) return fail("property name '" + name + "' needs JSON escapes");
          Prop p;
          p.name = name;
          p.required = std::find(req.begin(), req.end(), name) != req.end();
          p.node = compile(sub, depth + 1);
          n.props.push_back(std::move(p));
        }
      }
      for (const auto &r : req) {
        bool found = false;
        for (const auto &p : n.props) found |= p.name == r;
        if (!found) return fail("required property '" + r + "' is not in properties");
      }
      const json::Value *ap = s.get("additionalProperties");
      if (ap && ap->is_bool()) n.additional = ap->b ? 0 : -1;
      else if (ap && ap->is_object()) n.additional = compile(*ap, depth + 1);
      else n.additional = props ? -1 : 0;  // strict: with "properties" (even empty) no other keys; without, any object
      return add(std::move(n));
    }
    if (type == "array") {
      n.k = K::array;
      const json::Value *it = s.get("items");
      n.items = it ? compile(*it, depth + 1) : 0;
      n.min_items = int_of(s.get("minItems"), 0);
      n.max_items = int_of(s.get("maxItems"), -1);
      if (n.max_items >= 0 && n.max_items < n.min_items) return fail("maxItems < minItems");
      if (n.min_items > 60000 || n.max_items > 60000) return fail("minItems / maxItems above 60000");
      return add(std::move(n));
    }
    if (type == "string") {
      n.k = K::string;
      n.min_len = int_of(s.get("minLength"), 0);
      n.max_len = int_of(s.get("maxLength"), -1);
      if (n.max_len >= 0 && n.max_len < n.min_len) return fail("maxLength < minLength");
      if (n.min_len > 60000 || n.max_len > 60000) return fail("minLength / maxLength above 60000");
      n.re = pat;
      if (n.re >= 0 && (n.min_len > 0 || n.max_len >= 0) && !length_tables(n)) return 0;
      return add(std::move(n));
    }
    if (type == "number") return 4;
    if (type == "integer") {
      n.k = K::integer;
      return add(std::move(n));
    }
    if (type == "boolean") {
      n.k = K::literals;
      n.lits = {"true", "false"};
      return add(std::move(n));
    }
    if (type == "null") {
      n.k = K::literals;
      n.lits = {"null"};
      return add(std::move(n));
    }
    return fail("unknown type '" + type + "'");
  }
};

// ---------------------------------------------------------------- the automaton

enum FT : uint8_t { F_VAL, F_OBJ, F_ARR, F_STR, F_NUM, F_LIT, F_KEY };
// object phases
enum : uint8_t { O_OPEN, O_KEY_DONE, O_VALUE, O_AFTER, O_COMMA };
// array phases
enum : uint8_t { A_OPEN, A_VALUE, A_AFTER, A_COMMA };
// string phases
enum : uint8_t { S_NORMAL, S_ESC, S_U1, S_U2, S_U3, S_U4 };
// number phases
enum : uint8_t { N_START, N_MINUS, N_ZERO, N_INT, N_DOT, N_FRAC, N_E, N_ESIGN, N_EXP };

struct Frame {
  uint32_t node = 0;
  uint8_t t = 0, ph = 0;
  uint16_t a = 0;  // obj: chosen property (O_KEY_DONE / O_VALUE), 0xffff = an additional key; arr: items; str: chars; num: digits; lit / key: position
  uint16_t b = 0;  // obj: next property index (ordered); str: 1 = a key string of the object below
  uint16_t u = 0;  // str with a pattern: the \uXXXX escape's digits so far
  uint32_t rs = 0;  // str with a pattern: the DFA state; a free key: its bytes so far (no implicit padding: frames are compared and hashed as bytes)
  uint64_t m = 0;  // lit / key: candidate mask; a free key: the declared names it may still become
};
static_assert(sizeof(Frame) == 24, "Frame has no padding bytes");

struct Config {
  uint8_t depth = 0, ws = 0, done = 0;
  Frame f[kMaxDepth];
  Frame &top() { return f[depth - 1]; }
  bool same(const Config &o) const {
    if (depth != o.depth || ws != o.ws || done != o.done) return false;
    return std::memcmp(f, o.f, sizeof(Frame) * depth) == 0;
  }
  [[nodiscard]] uint32_t hash() const {
    constexpr uint64_t kFnvBasis = 0xcbf29ce484222325ull, kFnvPrime = 0x100000001b3ull;  // FNV-1a, over 64-bit words
    uint64_t h = (kFnvBasis ^ (uint64_t{depth} | uint64_t{ws} << 8 | uint64_t{done} << 16)) * kFnvPrime;
    for (const Frame &x : std::span(f, depth))
      for (const uint64_t word : std::bit_cast<std::array<uint64_t, sizeof(Frame) / sizeof(uint64_t)>>(x)) {
        h = (h ^ word) * kFnvPrime;
        h ^= h >> 32;  // a product carries upwards only: bring the high bits back down
      }
    return static_cast<uint32_t>(h);
  }
  void key(std::string &out) const {
    out.push_back(static_cast<char>(depth));
    out.push_back(static_cast<char>(ws));
    out.push_back(static_cast<char>(done));
    out.append(reinterpret_cast<const char *>(f), sizeof(Frame) * depth);
  }
};

// The live configurations of a state, each once.
class ConfigSet {
 public:
  void add(const Config &c) {
    const uint32_t h = c.hash();
    bool hash_seen = false;
    for (const uint32_t x : hashes_) hash_seen |= x == h;  // no early exit: the compiler makes it a vector loop
    if (hash_seen && std::ranges::any_of(configs_, [&](const Config &o) { return o.same(c); })) return;
    if (configs_.size() == kMaxConfigs) {
      overflowed_ = true;
      return;
    }
    configs_.push_back(c);
    hashes_.push_back(h);
  }
  void clear() {
    configs_.clear();
    hashes_.clear();
    overflowed_ = false;
  }
  // A configuration found no room: the set misses continuations the schema allows.
  [[nodiscard]] bool overflowed() const { return overflowed_; }
  [[nodiscard]] bool empty() const { return configs_.empty(); }
  [[nodiscard]] size_t size() const { return configs_.size(); }
  const Config &operator[](size_t i) const { return configs_[i]; }
  auto begin() const { return configs_.begin(); }
  auto end() const { return configs_.end(); }

 private:
  std::vector<Config> configs_;
  std::vector<uint32_t> hashes_;  // per configuration, side by side: the search for an equal one reads 4 bytes each
  bool overflowed_ = false;
};

struct Grammar {
  std::vector<Node> nodes;
  std::vector<Pat> pats;
  int root = 0;

  // The DFA state after code point cp's UTF-8 bytes from s, -1 = no match can follow.
  static int32_t re_step_cp(const RegexDfa &d, int32_t s, uint32_t cp) {
    std::string o;
    unicode::append_utf8(static_cast<char32_t>(cp), o);
    for (size_t i = 0; i < o.size() && s >= 0; ++i) s = d.step(s, static_cast<uint8_t>(o[i]));
    return s;
  }

  // A value of `node` starts with byte b at the top of c (the VAL frame there is replaced).
  void start_value(Config c, int node, uint8_t b, ConfigSet &out) const {
    const Node &n = nodes[static_cast<size_t>(node)];
    Frame &f = c.top();
    f = Frame{};
    f.node = static_cast<uint32_t>(node);
    switch (n.k) {
      case K::union_:
        for (int br : n.branches) start_value(c, br, b, out);
        return;
      case K::object:
        if (b != '{' || c.depth >= kMaxDepth) return;
        f.t = F_OBJ;
        f.ph = O_OPEN;
        c.ws = 0;
        out.add(c);
        return;
      case K::array:
        if (b != '[' || c.depth >= kMaxDepth) return;
        f.t = F_ARR;
        f.ph = A_OPEN;
        c.ws = 0;
        out.add(c);
        return;
      case K::string:
        if (b != '"') return;
        f.t = F_STR;
        f.ph = S_NORMAL;
        if (n.re >= 0) f.rs = static_cast<uint32_t>(pats[static_cast<size_t>(n.re)].d.start);
        c.ws = 0;
        out.add(c);
        return;
      case K::number:
      case K::integer:
        f.t = F_NUM;
        f.ph = N_START;
        c.ws = 0;
        feed(c, b, out);
        return;
      case K::literals:
        f.t = F_LIT;
        f.a = 0;
        f.m = n.lits.size() >= 64 ? ~0ull : (1ull << n.lits.size()) - 1;
        c.ws = 0;
        feed(c, b, out);
        return;
    }
  }

  // The top frame completed: pop it and let the parent advance.
  void complete(Config c, ConfigSet &out) const {
    --c.depth;
    if (c.depth == 0) {
      c.done = 1;
      c.ws = 0;
      out.add(c);
      return;
    }
    Frame &p = c.top();
    if (p.t == F_OBJ) {
      p.ph = O_AFTER;
    } else if (p.t == F_ARR) {
      const Node &n = nodes[p.node];
      p.ph = A_AFTER;
      if (n.min_items > 0 || n.max_items >= 0) {
        // without maxItems a count past minItems changes nothing: kept there, so later items meet the states of earlier ones
        p.a = static_cast<uint16_t>(std::min<int64_t>(p.a + 1, n.max_items >= 0 ? 65535 : n.min_items));
      }
    }
    c.ws = 0;
    out.add(c);
  }

  // Candidate properties for the next key: index >= next, none required skipped.
  static uint64_t key_candidates(const Node &n, int next) {
    uint64_t m = 0;
    for (size_t i = static_cast<size_t>(next); i < n.props.size(); ++i) {
      m |= 1ull << i;
      if (n.props[i].required) break;
    }
    return m;
  }
  static bool required_left(const Node &n, int next) {
    for (size_t i = static_cast<size_t>(next); i < n.props.size(); ++i)
      if (n.props[i].required) return true;
    return false;
  }

  // A key starts (the opening quote was read) in object frame p of c.
  void start_key(Config c, ConfigSet &out) const {
    const Frame p = c.top();
    const Node &n = nodes[p.node];
    const uint64_t cand = key_candidates(n, p.b);
    c.ws = 0;
    if (cand) {  // a declared property
      Config k = c;
      Frame &f = k.f[k.depth++];
      f = Frame{};
      f.t = F_KEY;
      f.node = p.node;
      f.m = cand;
      out.add(k);
    }
    if (n.additional >= 0) {  // any other key: a free string
      Config k = c;
      k.top().a = 0xffff;
      Frame &f = k.f[k.depth++];
      f = Frame{};
      f.t = F_STR;
      f.node = 3;
      f.b = 1;
      // never a declared name: its value would escape the name's own schema, and a required one would still be due
      f.m = n.props.size() >= 64 ? ~0ull : (1ull << n.props.size()) - 1;
      out.add(k);
    }
  }

  bool ws_ok(Config &c) const {
    if (c.ws >= kMaxWs) return false;
    ++c.ws;
    return true;
  }

  // Can the configuration end here (end of input)? Numbers and literals at the top end on it.
  bool can_end(const Config &c) const {
    if (c.done) return true;
    if (c.depth != 1) return false;
    const Frame &f = c.f[0];
    if (f.t == F_NUM) return f.ph == N_ZERO || f.ph == N_INT || f.ph == N_FRAC || f.ph == N_EXP;
    if (f.t == F_LIT) return lit_complete(f);
    return false;
  }
  bool lit_complete(const Frame &f) const {
    const Node &n = nodes[f.node];
    for (size_t i = 0; i < n.lits.size(); ++i)
      if (((f.m >> i) & 1) && n.lits[i].size() == f.a) return true;
    return false;
  }

  // Feeds one byte to c; the configurations that accept it go to out.
  void feed(Config c, uint8_t b, ConfigSet &out) const {
    // No whitespace around the root value: the root rule is the value alone, so after </think> the
    // first token is the value's, not "\n\n". Whitespace inside the value is allowed.
    if (c.done) return;
    Frame &f = c.top();
    switch (f.t) {
      case F_VAL:
        if (is_ws(b)) {
          if (c.depth > 1 && ws_ok(c)) out.add(c);
          return;
        }
        start_value(c, static_cast<int>(f.node), b, out);
        return;
      case F_OBJ: {
        const Node &n = nodes[f.node];
        switch (f.ph) {
          case O_OPEN:
          case O_COMMA:
            if (is_ws(b)) {
              if (ws_ok(c)) out.add(c);
            } else if (b == '"') {
              start_key(c, out);
            } else if (b == '}' && f.ph == O_OPEN && !required_left(n, f.b)) {
              complete(c, out);
            }
            return;
          case O_KEY_DONE:
            if (is_ws(b)) {
              if (ws_ok(c)) out.add(c);
            } else if (b == ':' && c.depth < kMaxDepth) {
              const int vn = f.a == 0xffff ? n.additional : n.props[f.a].node;
              f.ph = O_VALUE;
              c.ws = 0;
              Frame &v = c.f[c.depth++];
              v = Frame{};
              v.t = F_VAL;
              v.node = static_cast<uint32_t>(vn);
              out.add(c);
            }
            return;
          case O_AFTER:
            if (is_ws(b)) {
              if (ws_ok(c)) out.add(c);
            } else if (b == ',') {
              if (key_candidates(n, f.b) || n.additional >= 0) {
                f.ph = O_COMMA;
                c.ws = 0;
                out.add(c);
              }
            } else if (b == '}' && !required_left(n, f.b)) {
              complete(c, out);
            }
            return;
          default:
            return;
        }
      }
      case F_ARR: {
        const Node &n = nodes[f.node];
        switch (f.ph) {
          case A_OPEN:
          case A_COMMA:
            if (is_ws(b)) {
              if (ws_ok(c)) out.add(c);
              return;
            }
            if (b == ']' && f.ph == A_OPEN && n.min_items <= 0) {
              complete(c, out);
              return;
            }
            if (f.ph == A_OPEN && n.max_items == 0) return;
            f.ph = A_VALUE;
            if (c.depth >= kMaxDepth) return;
            {
              Frame &v = c.f[c.depth++];
              v = Frame{};
              v.t = F_VAL;
              v.node = static_cast<uint32_t>(n.items);
              c.ws = 0;
              start_value(c, n.items, b, out);
            }
            return;
          case A_AFTER:
            if (is_ws(b)) {
              if (ws_ok(c)) out.add(c);
            } else if (b == ',') {
              if (n.max_items < 0 || f.a < n.max_items) {
                f.ph = A_COMMA;
                c.ws = 0;
                out.add(c);
              }
            } else if (b == ']' && f.a >= n.min_items) {
              complete(c, out);
            }
            return;
          default:
            return;
        }
      }
      case F_STR: {
        const Node &n = nodes[f.node];
        const bool bounded = n.min_len > 0 || n.max_len >= 0;
        // a pattern sees the decoded value: the bytes as they are, an escape's character once it is complete; with
        // length bounds, every state it reaches must still leave a match of an allowed length
        const Pat *pat = n.re >= 0 ? &pats[static_cast<size_t>(n.re)] : nullptr;
        const RegexDfa *re = pat ? &pat->d : nullptr;
        auto step = [&](uint8_t v) {
          const int32_t t = re->step(static_cast<int32_t>(f.rs), v);
          if (t < 0 || !fits(n, t, f.a)) return false;
          f.rs = static_cast<uint32_t>(t);
          return true;
        };
        // can an escape continue here: one BMP character (\uXXXX can write any; the short escapes are some of them)?
        // none mid-character, nor where no character keeps the match in bounds
        auto escapable = [&] {
          for (int32_t t : pat->bmp[f.rs])
            if (fits(n, t, f.a)) return true;
          return false;
        };
        switch (f.ph) {
          case S_NORMAL:
            if (b == '"') {
              if (bounded && f.a < n.min_len) return;
              if (re && !re->accept[f.rs]) return;
              if (f.b == 1) {  // a free key: the object below takes it
                const Node &o = nodes[c.f[c.depth - 2].node];
                for (size_t i = 0; i < o.props.size(); ++i)
                  if (((f.m >> i) & 1) && o.props[i].name.size() == f.rs) return;
                --c.depth;
                c.top().ph = O_KEY_DONE;
                c.ws = 0;
                out.add(c);
                return;
              }
              complete(c, out);
              return;
            }
            if (b < 0x20) return;
            if (bounded && (b & 0xC0) != 0x80) {  // a new character
              if (n.max_len >= 0 && f.a >= n.max_len) return;
              // without maxLength a length past minLength changes nothing: kept there (one state, one mask)
              f.a = static_cast<uint16_t>(std::min<int64_t>(f.a + 1, n.max_len >= 0 ? 65535 : n.min_len));
            }
            if (f.m) {  // a free key that is still the start of a declared name
              const Node &o = nodes[c.f[c.depth - 2].node];
              uint64_t keep = 0;
              for (size_t i = 0; b != '\\' && i < o.props.size(); ++i)
                if (((f.m >> i) & 1) && o.props[i].name.size() > f.rs && static_cast<uint8_t>(o.props[i].name[f.rs]) == b) keep |= 1ull << i;
              f.m = keep;
              f.rs = keep ? f.rs + 1 : 0;
            }
            if (b == '\\') {
              if (re && !escapable()) return;
              f.ph = S_ESC;
            } else if (re && !step(b)) {
              return;
            }
            out.add(c);
            return;
          case S_ESC:
            if (b == 'u') {
              if (re && !escapable()) return;
              f.ph = S_U1;
              f.u = 0;
            } else if (std::strchr("\"\\/bfnrt", b) && b) {
              f.ph = S_NORMAL;
              if (re) {
                static const char from[] = "\"\\/bfnrt", to[] = "\"\\/\b\f\n\r\t";
                if (!step(static_cast<uint8_t>(to[std::strchr(from, b) - from]))) return;
              }
            } else {
              return;
            }
            out.add(c);
            return;
          default:  // \uXXXX
            if (!std::isxdigit(b)) return;
            if (re) {
              // the digits so far must leave a code point the pattern can take, in bounds (no surrogates: a pair is
              // not followed here); the last one steps the DFA by its UTF-8 bytes
              const int digits = f.ph - S_U1 + 1;
              const uint32_t v = (static_cast<uint32_t>(f.u) << 4) | static_cast<uint32_t>(std::isdigit(b) ? b - '0' : (b | 0x20) - 'a' + 10);
              const int rest = 4 - digits;
              const uint32_t lo = v << (4 * rest), hi = lo + (1u << (4 * rest)) - 1;
              int32_t to = -1;
              for (uint32_t cp = lo; cp <= hi && to < 0; ++cp) {
                if (cp >= 0xD800 && cp <= 0xDFFF) continue;
                to = re_step_cp(*re, static_cast<int32_t>(f.rs), cp);
                if (to >= 0 && !fits(n, to, f.a)) to = -1;
              }
              if (to < 0) return;
              f.u = static_cast<uint16_t>(v);
              if (digits == 4) {
                f.rs = static_cast<uint32_t>(to);
                f.u = 0;
              }
            }
            f.ph = f.ph == S_U4 ? static_cast<uint8_t>(S_NORMAL) : static_cast<uint8_t>(f.ph + 1);
            out.add(c);
            return;
        }
      }
      case F_NUM: {
        const bool integer = nodes[f.node].k == K::integer;
        const bool digit = b >= '0' && b <= '9';
        auto next = [&](uint8_t ph, bool count) {
          if (count) {
            if (f.a >= kMaxNumDigits) return;
            ++f.a;
          } else {
            f.a = 0;
          }
          f.ph = ph;
          out.add(c);
        };
        switch (f.ph) {
          case N_START:
            if (b == '-') next(N_MINUS, false);
            else if (b == '0') next(N_ZERO, true);
            else if (digit) next(N_INT, true);
            return;
          case N_MINUS:
            if (b == '0') next(N_ZERO, true);
            else if (digit) next(N_INT, true);
            return;
          case N_ZERO:
          case N_INT:
            if (digit && f.ph == N_INT) next(N_INT, true);
            else if (b == '.' && !integer) next(N_DOT, false);
            else if ((b == 'e' || b == 'E') && !integer) next(N_E, false);
            else if (!digit) end_then(c, b, out);
            return;
          case N_DOT:
            if (digit) next(N_FRAC, true);
            return;
          case N_FRAC:
            if (digit) next(N_FRAC, true);
            else if (b == 'e' || b == 'E') next(N_E, false);
            else end_then(c, b, out);
            return;
          case N_E:
            if (b == '+' || b == '-') next(N_ESIGN, false);
            else if (digit) next(N_EXP, true);
            return;
          case N_ESIGN:
            if (digit) next(N_EXP, true);
            return;
          case N_EXP:
            if (digit) next(N_EXP, true);
            else end_then(c, b, out);
            return;
          default:
            return;
        }
      }
      case F_LIT: {
        const Node &n = nodes[f.node];
        uint64_t keep = 0;
        bool whole = false;
        for (size_t i = 0; i < n.lits.size(); ++i) {
          if (!((f.m >> i) & 1)) continue;
          const std::string &l = n.lits[i];
          if (l.size() == f.a) whole = true;
          else if (static_cast<uint8_t>(l[f.a]) == b) keep |= 1ull << i;
        }
        if (whole) end_then(c, b, out);  // a complete literal ends at this byte (fork)
        if (keep) {
          Config k = c;
          Frame &g = k.top();
          g.m = keep;
          ++g.a;
          k.ws = 0;
          out.add(k);
        }
        return;
      }
      case F_KEY: {
        const Node &n = nodes[f.node];
        if (b == '"') {
          for (size_t i = 0; i < n.props.size(); ++i)
            if (((f.m >> i) & 1) && n.props[i].name.size() == f.a) {
              --c.depth;
              Frame &p = c.top();
              p.ph = O_KEY_DONE;
              p.a = static_cast<uint16_t>(i);
              p.b = static_cast<uint16_t>(i + 1);
              c.ws = 0;
              out.add(c);
              return;
            }
          return;
        }
        uint64_t keep = 0;
        for (size_t i = 0; i < n.props.size(); ++i)
          if (((f.m >> i) & 1) && n.props[i].name.size() > f.a && static_cast<uint8_t>(n.props[i].name[f.a]) == b) keep |= 1ull << i;
        if (!keep) return;
        f.m = keep;
        ++f.a;
        out.add(c);
        return;
      }
      default:
        return;
    }
  }

  // The top frame (a number or literal) ends before byte b: pop it, then feed b to what is below.
  void end_then(Config c, uint8_t b, ConfigSet &out) const {
    ConfigSet tmp;
    complete(c, tmp);
    for (auto &x : tmp) feed(x, b, out);
  }

  Config initial() const {
    Config c;
    c.depth = 1;
    c.f[0].t = F_VAL;
    c.f[0].node = static_cast<uint32_t>(root);
    return c;
  }
};

}  // namespace

// ---------------------------------------------------------------- the vocabulary

struct ConstraintVocab::Impl {
  int64_t vocab = 0;
  std::vector<std::string> bytes;  // per id; empty = never allowed inside a document
  std::vector<int32_t> eos;
  // byte trie: node 0 = root; children as (byte, node) runs; ids ending at a node
  struct TNode {
    uint32_t child = 0, nchild = 0;  // into edges
    uint32_t ids = 0, nids = 0;  // into tok_ids
  };
  std::vector<TNode> nodes;
  std::vector<std::pair<uint8_t, uint32_t>> edges;
  std::vector<int32_t> tok_ids;
  // the tokens without a quote, backslash or control byte (free inside a plain string), as a mask,
  // and the trie of the others
  std::vector<uint64_t> plain;
  std::vector<uint16_t> chars;  // per id: the characters it adds to a string (its bytes that are no UTF-8 continuation)
  int longest = 0;  // the most of them
  std::vector<TNode> s_nodes;
  std::vector<std::pair<uint8_t, uint32_t>> s_edges;
  std::vector<int32_t> s_tok_ids;

  static void build_trie(const std::vector<std::pair<std::string, int32_t>> &toks, std::vector<TNode> &nodes,
                         std::vector<std::pair<uint8_t, uint32_t>> &edges, std::vector<int32_t> &ids) {
    // toks sorted by bytes: build level by level with an explicit recursion over ranges
    nodes.assign(1, TNode{});
    edges.clear();
    ids.clear();
    struct Work {
      size_t lo, hi, depth;
      uint32_t node;
    };
    std::vector<Work> st{{0, toks.size(), 0, 0}};
    while (!st.empty()) {
      const Work w = st.back();
      st.pop_back();
      size_t i = w.lo;
      // ids ending exactly here
      TNode &tn = nodes[w.node];
      tn.ids = static_cast<uint32_t>(ids.size());
      while (i < w.hi && toks[i].first.size() == w.depth) ids.push_back(toks[i++].second);
      tn.nids = static_cast<uint32_t>(ids.size()) - tn.ids;
      // children
      std::vector<Work> kids;
      const uint32_t first_edge = static_cast<uint32_t>(edges.size());
      while (i < w.hi) {
        const uint8_t b = static_cast<uint8_t>(toks[i].first[w.depth]);
        size_t j = i;
        while (j < w.hi && static_cast<uint8_t>(toks[j].first[w.depth]) == b) ++j;
        const uint32_t child = static_cast<uint32_t>(nodes.size());
        nodes.push_back(TNode{});
        edges.push_back({b, child});
        kids.push_back({i, j, w.depth + 1, child});
        i = j;
      }
      nodes[w.node].child = first_edge;
      nodes[w.node].nchild = static_cast<uint32_t>(edges.size()) - first_edge;
      for (auto it = kids.rbegin(); it != kids.rend(); ++it) st.push_back(*it);
    }
  }
};

ConstraintVocab::ConstraintVocab() : impl_(std::make_unique<Impl>()) {}
ConstraintVocab::~ConstraintVocab() = default;
int64_t ConstraintVocab::vocab() const { return impl_->vocab; }

std::shared_ptr<const ConstraintVocab> ConstraintVocab::build(const Tokenizer &tok, int64_t model_vocab, const std::vector<int32_t> &eos) {
  std::shared_ptr<ConstraintVocab> v(new ConstraintVocab());
  Impl &m = *v->impl_;
  m.vocab = model_vocab;
  m.eos = eos;
  m.bytes.assign(static_cast<size_t>(model_vocab), {});
  m.plain.assign(static_cast<size_t>((model_vocab + 63) / 64), 0);
  m.chars.assign(static_cast<size_t>(model_vocab), 0);
  std::vector<std::pair<std::string, int32_t>> all, special;
  const int32_t n = std::min<int64_t>(tok.vocab_size(), model_vocab);
  for (int32_t id = 0; id < n; ++id) {
    if (tok.is_special(id)) continue;
    std::string s;
    tok.decode_piece(id, s, false);
    if (s.empty()) continue;
    bool plain = true;
    int chars = 0;
    for (unsigned char ch : s) plain &= ch != '"' && ch != '\\' && ch >= 0x20, chars += (ch & 0xC0) != 0x80;
    m.chars[static_cast<size_t>(id)] = static_cast<uint16_t>(std::min(chars, 65535));
    m.longest = std::max(m.longest, chars);
    if (plain) m.plain[static_cast<size_t>(id) >> 6] |= 1ull << (id & 63);
    else special.push_back({s, id});
    all.push_back({s, id});
    m.bytes[static_cast<size_t>(id)] = std::move(s);
  }
  auto cmp = [](const auto &a, const auto &b) { return a.first < b.first || (a.first == b.first && a.second < b.second); };
  std::sort(all.begin(), all.end(), cmp);
  std::sort(special.begin(), special.end(), cmp);
  Impl::build_trie(all, m.nodes, m.edges, m.tok_ids);
  Impl::build_trie(special, m.s_nodes, m.s_edges, m.s_tok_ids);
  return v;
}

// ---------------------------------------------------------------- spec + per-request constraint

namespace {

class Spec;

struct Mask {
  std::vector<uint64_t> bits;
  bool complete = true;  // false: a state behind one of the tokens overflowed, so bits may miss tokens the schema allows
  bool too_much = false;  // more work than kMaxMaskWork: bits are not usable
};

class Constraint final : public core::TokenConstraint {
 public:
  Constraint(const Spec &s, int32_t start_after);
  const uint64_t *allowed() override;
  void accept(int32_t token) override;
  int32_t waiting_for() const override { return wait_; }
  void forced(std::vector<int32_t> &out, int max) override;
  std::unique_ptr<core::TokenConstraint> clone() const override { return std::make_unique<Constraint>(*this); }
  bool failed() const override { return failed_; }
  std::string failure() const override { return failure_; }
  bool complete() const;
  int computed = 0;

 private:
  const Spec &s_;
  int32_t wait_;
  void fail_overflow();

  bool failed_ = false;
  std::string failure_;
  ConfigSet set_;
  std::shared_ptr<const Mask> mask_;  // keeps the cached mask alive
};

class Spec final : public core::ConstraintSpec {
 public:
  Spec(Grammar g, std::shared_ptr<const ConstraintVocab> v, int32_t start_after) : g_(std::move(g)), v_(std::move(v)), start_after_(start_after) {}
  std::unique_ptr<core::TokenConstraint> start() const override { return std::make_unique<Constraint>(*this, start_after_); }
  const Grammar &grammar() const { return g_; }
  const ConstraintVocab::Impl &vocab() const { return v_->impl(); }

  // The mask of a state, cached by its configurations.
  std::shared_ptr<const Mask> mask(const ConfigSet &state, bool &computed) const {
    ConfigSet shorter;
    if (std::ranges::any_of(state, [&](const Config &c) { return same_length(c) >= 0; }))
      for (Config c : state) {
        if (const int n = same_length(c); n >= 0) c.top().a = static_cast<uint16_t>(n);
        shorter.add(c);
      }
    const ConfigSet &set = shorter.empty() ? state : shorter;
    std::string key;
    for (const auto &c : set) c.key(key);
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (const auto it = cache_.find(key); it != cache_.end()) {
        computed = false;
        return it->second;
      }
    }
    computed = true;
    auto m = std::make_shared<Mask>(compute(set));
    std::lock_guard<std::mutex> lk(mu_);
    if (cache_.size() >= kMaxMasks) cache_.clear();
    cache_.emplace(std::move(key), m);
    return m;
  }

  bool can_end(const ConfigSet &set) const {
    for (const auto &c : set)
      if (g_.can_end(c)) return true;
    return false;
  }

  void feed_all(const ConfigSet &in, uint8_t b, ConfigSet &out) const {
    out.clear();
    for (const auto &c : in) g_.feed(c, b, out);
  }

 private:
  // A string's length where no token can tell it from a shorter one: the shortest such length, so that a long string
  // with maxLength meets one mask and not one per character. -1: the length stays.
  int same_length(const Config &c) const {
    if (c.done || c.depth == 0) return -1;
    const Frame &f = c.f[c.depth - 1];
    if (f.t != F_STR) return -1;
    const Node &n = g_.nodes[f.node];
    const int64_t reach = vocab().longest;
    if (n.max_len < 0) return -1;  // (Grammar::feed keeps the count at minLength)
    if (n.len && !n.len->run_start.empty()) {  // a pattern too: the lengths that fit it alike
      const int32_t first = n.len->run_start[f.a];
      return n.len->run_end[f.a] - f.a >= reach && first != f.a ? first : -1;
    }
    if (n.max_len - f.a < reach) return -1;
    const int same = f.a >= n.min_len ? static_cast<int>(n.min_len) : n.min_len - f.a > reach ? 0 : f.a;
    return same == f.a ? -1 : same;
  }

  Mask compute(const ConfigSet &set) const {
    const auto &V = vocab();
    Mask m{.bits = std::vector<uint64_t>(static_cast<size_t>((V.vocab + 63) / 64), 0)};
    auto allow = [&](int32_t id) { m.bits[static_cast<size_t>(id) >> 6] |= 1ull << (id & 63); };
    // Inside a string without a pattern (and not in an escape) every plain token that fits its maxLength keeps it: no
    // walk for those, only for the tokens with a quote / backslash / control byte.
    ConfigSet strings, others;
    int64_t room = -1;  // the most characters one of the strings still takes
    for (const Config &c : set) {
      const Frame *f = c.done || c.depth == 0 ? nullptr : &c.f[c.depth - 1];
      const Node *n = f ? &g_.nodes[f->node] : nullptr;
      const bool string = f && f->t == F_STR && f->ph == S_NORMAL && n->re < 0;
      if (string) room = std::max(room, n->max_len < 0 ? INT64_MAX : n->max_len - f->a);
      (string ? strings : others).add(c);
    }
    int64_t work = kMaxMaskWork;
    if (!strings.empty()) {
      if (room >= V.longest) m.bits = V.plain;
      else
        for (size_t w = 0; w < V.plain.size(); ++w)
          for (uint64_t b = V.plain[w]; b; b &= b - 1)
            if (const size_t id = w * 64 + static_cast<size_t>(std::countr_zero(b)); V.chars[id] <= room) m.bits[w] |= b & -b;
      m.complete = walk(strings, V.s_nodes, V.s_edges, V.s_tok_ids, allow, work);
    }
    if (!others.empty()) m.complete &= walk(others, V.nodes, V.edges, V.tok_ids, allow, work);
    m.too_much = work < 0;
    if (can_end(set))
      for (int32_t e : V.eos)
        if (e >= 0 && e < V.vocab) allow(e);
    return m;
  }

  // false: a state on the way overflowed (Mask::complete), or work ran out
  template <class Allow>
  [[nodiscard]] bool walk(const ConfigSet &root, const std::vector<ConstraintVocab::Impl::TNode> &nodes,
            const std::vector<std::pair<uint8_t, uint32_t>> &edges, const std::vector<int32_t> &ids, Allow allow, int64_t &work) const {
    if (nodes.empty()) return true;
    bool complete = true;
    std::vector<ConfigSet> level(2);
    level[0] = root;
    struct It {
      uint32_t node, e;
    };
    std::vector<It> st{{0, 0}};
    while (!st.empty()) {
      It &it = st.back();
      const auto &tn = nodes[it.node];
      if (it.e == tn.nchild) {
        st.pop_back();
        continue;
      }
      const auto [b, child] = edges[tn.child + it.e];
      ++it.e;
      const size_t d = st.size();
      if (level.size() <= d) level.resize(d + 1);
      if ((work -= static_cast<int64_t>(level[d - 1].size())) < 0) return false;
      feed_all(level[d - 1], b, level[d]);
      complete &= !level[d].overflowed();
      if (level[d].empty()) continue;
      const auto &cn = nodes[child];
      for (uint32_t k = 0; k < cn.nids; ++k) allow(ids[cn.ids + k]);
      if (cn.nchild) st.push_back({child, 0});
    }
    return complete;
  }

  Grammar g_;
  std::shared_ptr<const ConstraintVocab> v_;
  int32_t start_after_;
  mutable std::mutex mu_;
  mutable std::unordered_map<std::string, std::shared_ptr<const Mask>> cache_;
};

Constraint::Constraint(const Spec &s, int32_t start_after) : s_(s), wait_(start_after) { set_.add(s.grammar().initial()); }

const uint64_t *Constraint::allowed() {
  if (wait_ >= 0 || failed_) return nullptr;
  bool computed = false;
  mask_ = s_.mask(set_, computed);
  if (computed) ++this->computed;
  if (mask_->too_much) {
    failed_ = true;
    failure_ = "the schema has too many alternatives at one place to match them in time (simplify its anyOf / oneOf)";
    return nullptr;
  }
  if (!mask_->complete) {
    fail_overflow();
    return nullptr;
  }
  return mask_->bits.data();
}

void Constraint::fail_overflow() {
  failed_ = true;
  failure_ = "the schema leaves more than " + std::to_string(kMaxConfigs) +
             " alternatives open at one point of the output (nested anyOf / oneOf lists multiply); use fewer, or put a property that tells them apart first";
}

bool Constraint::complete() const { return wait_ < 0 && !failed_ && s_.can_end(set_); }

namespace {

// The allowed tokens of a mask, unless there are more than `limit` (then false).
bool few_allowed(const std::vector<uint64_t> &m, size_t limit, std::vector<int32_t> &ids) {
  ids.clear();
  for (size_t w = 0; w < m.size(); ++w)
    for (uint64_t b = m[w]; b; b &= b - 1) {
      if (ids.size() == limit) return false;
      ids.push_back(static_cast<int32_t>(w * 64 + static_cast<size_t>(std::countr_zero(b))));
    }
  return true;
}

}  // namespace

void Constraint::forced(std::vector<int32_t> &out, int max) {
  out.clear();
  if (wait_ >= 0 || failed_ || max <= 0) return;
  const auto &V = s_.vocab();
  constexpr size_t kMaxBytes = 64, kFew = 256;
  // the forced bytes: while the document cannot end here and every allowed token starts with the same byte
  std::string F;
  ConfigSet st = set_, next;
  std::vector<int32_t> ids;
  while (F.size() < kMaxBytes && !s_.can_end(st)) {
    bool computed = false;
    const auto m = s_.mask(st, computed);
    if (!m->complete || !few_allowed(m->bits, kFew, ids) || ids.empty()) break;  // a free string, a number, ...: not forced
    int first = -1;
    bool one = true;
    for (int32_t t : ids) {
      const std::string &b = V.bytes[static_cast<size_t>(t)];
      if (b.empty()) continue;  // EOS (cannot be allowed here: the document cannot end)
      const int c = static_cast<unsigned char>(b[0]);
      if (first < 0) first = c;
      else if (c != first) one = false;
    }
    if (!one || first < 0) break;
    s_.feed_all(st, static_cast<uint8_t>(first), next);
    if (next.empty()) break;
    std::swap(st, next);
    F.push_back(static_cast<char>(first));
  }
  // the tokens: at each point the longest allowed token that lies inside F
  ConfigSet cur = set_;
  size_t at = 0;
  while (at < F.size() && static_cast<int>(out.size()) < max) {
    bool computed = false;
    const auto m = s_.mask(cur, computed);
    if (!m->complete || !few_allowed(m->bits, kFew, ids)) break;
    int32_t best = -1;
    size_t blen = 0;
    for (int32_t t : ids) {
      const std::string &b = V.bytes[static_cast<size_t>(t)];
      if (b.size() > blen && at + b.size() <= F.size() && F.compare(at, b.size(), b) == 0) best = t, blen = b.size();
    }
    if (best < 0) break;
    for (unsigned char c : V.bytes[static_cast<size_t>(best)]) {
      s_.feed_all(cur, c, next);
      std::swap(cur, next);
    }
    if (cur.empty()) break;
    out.push_back(best);
    at += blen;
  }
}

void Constraint::accept(int32_t token) {
  if (wait_ >= 0) {
    if (token == wait_) wait_ = -1;
    return;
  }
  if (failed_) return;
  const auto &V = s_.vocab();
  if (std::find(V.eos.begin(), V.eos.end(), token) != V.eos.end()) return;
  if (token < 0 || token >= V.vocab || V.bytes[static_cast<size_t>(token)].empty()) {
    failed_ = true;
    return;
  }
  ConfigSet next;
  for (unsigned char b : V.bytes[static_cast<size_t>(token)]) {
    s_.feed_all(set_, b, next);
    if (next.overflowed()) {
      fail_overflow();
      return;
    }
    std::swap(set_, next);
    if (set_.empty()) {
      failed_ = true;
      return;
    }
  }
}

}  // namespace

std::shared_ptr<const core::ConstraintSpec> compile_json_constraint(const json::Value &schema, bool raw_choice,
                                                                    std::shared_ptr<const ConstraintVocab> vocab, int32_t start_after,
                                                                    std::string &err) {
  Grammar g;
  if (raw_choice) {
    if (!schema.is_array() || schema.arr.empty()) {
      err = "guided_choice must be a non-empty list of strings";
      return nullptr;
    }
    if (schema.arr.size() > kMaxLits) {
      err = "guided_choice has more than " + std::to_string(kMaxLits) + " choices";
      return nullptr;
    }
    Compiler c(schema);
    Node n;
    n.k = K::literals;
    for (const auto &v : schema.arr) {
      if (!v.is_string() || v.str.empty()) {
        err = "guided_choice must be a list of non-empty strings";
        return nullptr;
      }
      n.lits.push_back(v.str);
    }
    g.nodes = std::move(c.nodes_);
    g.nodes.push_back(std::move(n));
    g.root = static_cast<int>(g.nodes.size()) - 1;
  } else {
    Compiler c(schema);
    const int root = c.compile(schema, 0);
    c.refuse_endless_unions();
    if (c.err.empty()) c.open_unions();
    if (!c.err.empty()) {
      err = c.err;
      return nullptr;
    }
    g.nodes = std::move(c.nodes_);
    g.pats = std::move(c.pats_);
    g.root = root;
  }
  return std::make_shared<Spec>(std::move(g), std::move(vocab), start_after);
}

WalkResult walk_constraint(const core::ConstraintSpec &spec, const std::vector<int32_t> &ids) {
  WalkResult r;
  auto c = spec.start();
  auto *k = static_cast<Constraint *>(c.get());
  for (size_t i = 0; i < ids.size(); ++i) {
    const uint64_t *m = k->allowed();
    if (m && !((m[static_cast<size_t>(ids[i]) >> 6] >> (ids[i] & 63)) & 1)) {
      r.first_rejected = static_cast<int>(i);
      break;
    }
    k->accept(ids[i]);
  }
  r.complete = k->complete();
  r.masks_computed = k->computed;
  return r;
}

}  // namespace xenithium:text
