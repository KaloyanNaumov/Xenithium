#include "grader.hpp"

#include <algorithm>

namespace xenithium::bench {
namespace {

constexpr size_t kAnswerShown = 120;  // characters of a wrong answer kept for the report

}  // namespace

void Grader::ask(std::string_view id, std::string_view category, std::string_view question, const std::string &prompt, AnswerKind kind,
                 std::string_view expected) {
  ChatRequest request = session.greedy(prompt + std::string(answer_instruction()), reply_tokens);
  request.ignore_eos = false;  // the reply ends where the model ends it
  // an answer needs no reasoning pass: asked without one unless the run turns thinking on, so the score does not hang on
  // how long a model thinks
  request.thinking = session.thinking() == Thinking::on ? Thinking::on : Thinking::off;
  const Sample sample = session.client().chat(request);
  if (!tally(result, sample)) return;
  const std::string given = answer_of(sample.text);
  const bool correct = is_correct(kind, expected, given);
  row_of(category).flag("correct").samples.push_back(correct ? 1 : 0);
  if (!correct)
    result.misses.push_back({std::string(id), std::string(category), std::string(question), std::string(expected), given.substr(0, kAnswerShown),
                             given.empty() ? (sample.finish_reason == "length" ? "no ANSWER line: the reply hit reply_tokens" : "no ANSWER line") : std::string()});
}

Row &Grader::row_of(std::string_view category) {
  const auto it = std::ranges::find_if(rows, [&](const Row &row) { return row.labels.front().second == category; });
  if (it != rows.end()) return *it;
  rows.push_back(Row::with_labels({{"category", std::string(category)}}));
  return rows.back();
}

ScenarioResult Grader::finish() {
  double correct = 0, asked = 0;
  for (Row &row : rows) {
    for (const double sample : row.metrics.front().samples) correct += sample, asked += 1;
    result.rows.push_back(std::move(row));
  }
  if (asked > 0) {
    Row all = Row::with_labels({{"category", "all"}});
    all.metric(std::string(metric::kQualityScore), "%", Better::higher).samples.push_back(100.0 * correct / asked);
    result.rows.push_back(std::move(all));
  }
  result.charts = {{ChartKind::dots, "Questions answered correctly", "category", {"correct"}, false}};
  return result;
}

}  // namespace xenithium::bench
