// Xenithium · the catalog's "Queue & connections" settings: the queue and the connections.
// One entry per setting: the field it fills, its bounds and its description (the help panel and the docs row of
// docs/server-env.md); the default is the field's initialiser.
#include "entries.hpp"

namespace xenithium::settings::entries {

namespace {

constexpr Choice kMaxQueueNames[] = {{"0", "unlimited"}};
constexpr Choice kQueuePolicyChoices[] = {{"fifo", "fifo (arrival order)"}, {"sjf", "sjf (smallest max_tokens)"}};
constexpr Choice kQueueTimeoutNames[] = {{"0", "forever"}};
constexpr Choice kIdleTimeoutNames[] = {{"0", "never"}};

constexpr Setting kEntries[] = {
    {.key = "XEN_MAX_QUEUE", .flag = "--max-queue", .label = "Max queued requests", .group = Group::queue, .kind = Kind::integer, .bounds = {.lo = 0},
     .names = kMaxQueueNames, .bind = bind<&serve::Options::max_queue>(), .value_hint = "N", .stub_reads = true,
     .brief = "How many requests may wait for a free slot. One more gets HTTP 429 (busy).\n"
         "\n"
         "`0`  no limit"},
    {.key = "XEN_QUEUE_POLICY", .flag = "--queue-policy", .label = "Queue policy", .group = Group::queue, .kind = Kind::choice,
     .bounds = {.choices = kQueuePolicyChoices}, .bind = bind<&serve::Options::queue_policy>(), .value_hint = "fifo|sjf", .stub_reads = true,
     .brief = "Which waiting request gets the next free slot.\n"
         "\n"
         "`fifo`  first come, first served\n"
         "`sjf`  the one asking for the fewest tokens first, so short jobs finish sooner"},
    {.key = "XEN_QUEUE_AGING", .flag = "--queue-aging", .label = "SJF aging", .group = Group::queue, .kind = Kind::real, .bounds = {.lo = 0},
     .bind = bind<&serve::Options::queue_aging_s>(), .unit = "s", .value_hint = "S", .stub_reads = true,
     .brief = "With `sjf`: after this many seconds of waiting, the oldest request goes first anyway, so long jobs are never starved."},
    {.key = "XEN_QUEUE_TIMEOUT", .flag = "--queue-timeout", .label = "Queue timeout", .group = Group::queue, .kind = Kind::real, .bounds = {.lo = 0},
     .names = kQueueTimeoutNames, .bind = bind<&serve::Options::queue_timeout_s>(), .unit = "s", .value_hint = "S", .stub_reads = true,
     .brief = "Seconds a request may wait for a slot before it is turned away with HTTP 503.\n"
         "\n"
         "`0`  wait forever"},
    {.key = "XEN_IDLE_TIMEOUT", .flag = "--idle-timeout", .label = "Idle keep-alive", .group = Group::queue, .kind = Kind::integer, .bounds = {.lo = 0},
     .names = kIdleTimeoutNames, .bind = bind<&serve::Options::idle_timeout_s>(), .unit = "s", .value_hint = "S", .stub_reads = true,
     .brief = "Seconds before an idle keep-alive connection is closed.\n"
         "\n"
         "`0`  never"},
    {.key = "XEN_CORS_ORIGIN", .flag = "--cors-origin", .label = "CORS origin", .group = Group::queue, .kind = Kind::text, .bounds = {.empty_ok = true},
     .bind = bind<&serve::Options::cors_origin>(), .value_hint = "O",
     .brief = "The `Access-Control-Allow-Origin` the API answers with, for web pages on other origins that call it.\n"
         "\n"
         "`*`  any origin\n"
         "\n"
         "Note: a browser front end on another host or port needs it; API clients do not read it."},
};

}  // namespace

std::span<const Setting> queue() { return kEntries; }

}  // namespace xenithium::settings::entries
