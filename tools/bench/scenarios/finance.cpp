// Scenario "finance": can the model read a company's financial statements and work out their figures? Questions on the
// income statement, balance sheet and cash flow statement of one company, each with one checkable answer, asked greedily
// and counted per category as the quality scenario does it. A model that misreads a statement fails here even when its
// speed and its general answers are sound.
#include "finance.hpp"
#include "grader.hpp"
#include "scenario.hpp"

namespace xenithium::bench {
namespace {

constexpr ParamSpec kParams[] = {
    {"reply_tokens", "1500", "the most tokens an answer may take; replies end on their own, so this only bounds a runaway one"},
};

class Finance final : public Scenario {
 public:
  std::string_view id() const override { return "finance"; }
  std::string_view title() const override { return "Financial statements (greedy, one checkable answer per question)"; }
  std::string_view about() const override {
    return "Seventeen questions on the income statement, balance sheet and cash flow statement of one company: margins, ratios, "
           "reconciling totals and a figure as JSON. The share answered correctly.";
  }
  std::span<const ParamSpec> params() const override { return kParams; }

  ScenarioResult run(Session &session, const Params &params) const override {
    Grader grader{session, static_cast<int>(params.integer("reply_tokens")), {}, {}};
    for (const QualityItem &item : finance_items()) {
      std::string prompt(item.passage);
      prompt += "\n\n";
      prompt += item.question;
      grader.ask(item.id, item.category, item.question, prompt, item.kind, item.answer);
    }
    session.progress("finance: the questions done");
    return grader.finish();
  }
};

}  // namespace

std::unique_ptr<Scenario> make_finance() { return std::make_unique<Finance>(); }

}  // namespace xenithium::bench
