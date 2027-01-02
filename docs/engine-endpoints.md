# Server endpoints for operators and the console

Beside the OpenAI-compatible API, `xenithium-server` answers a few endpoints under `/xenithium/v1/` that report what
it is doing: its state, settings, counters, a live event stream, the last finished requests, and a drain before a
restart. The web console reads them; `curl` and scripts can too. Nothing here changes a response of the OpenAI API.

Common rules:

- Bodies are JSON with a `schema` field (`xenithium.status/1`, ...); keys are snake_case and carry their unit
  (`_ms`, `_s`, `_tokens`, `_gib`); times are Unix milliseconds. A value the server does not know is `null`.
- Every `GET` also answers `HEAD` (the head alone). A wrong method gets 405, an unknown path under `/xenithium/v1/` 404.
- Errors have the OpenAI API's error body: `{"error": {"message", "type", "param", "code"}}`.
- Who may call what: `status`, `config`, `stats` and `events` answer anyone who reaches the port, like `/metrics`;
  with API keys required (`XEN_API_KEYS_FILE`, `"require": true`) they and `/metrics` take a key, the admin token or
  a program on this machine.
  `requests`, `drain` and `control` answer admins only: a program on this machine (a loopback connection whose request carries
  no proxy forwarding header and no `Origin`, with an address or `localhost` as its `Host`; off with
  `XEN_LOOPBACK_ADMIN=0`), or a client that sends `Authorization: Bearer` with the value of `XEN_ADMIN_TOKEN`; any
  other gets 401 (`AuthenticationError`). In `events`, request ids, client names and `request` events also go to
  admins only; a wrong admin token from a client that is not an admin without it gets 401 there too (no token: the
  stream without them). After 5 wrong tokens from one address, its tries wait (429 with `Retry-After`, up to 30 s).
  See `docs/server-env.md` for the admin token, the API keys file and the wait.

The server starts to listen once the model is loaded and warmed up, so it always reports `serving` or `draining`
(never `loading` or `warming`: until it listens, nothing answers).

## GET /xenithium/v1/status

What is running: build, model, cards, slots, KV pool, queue, how it was configured.

```json
{
  "schema": "xenithium.status/1",
  "state": "serving",
  "started_at_ms": 1795436280000,
  "uptime_s": 11520,
  "version": "v0.2.0-5-gabc1234",
  "commit": "abc1234",
  "model": {"id": "qwen38-flash-next", "arch": "qwen38", "weights_id": "<64 hex digits>", "max_context_tokens": 262144},
  "cards": [{"index": 0, "name": "Intel Arc Pro B70", "pci": "0000:03:00.0", "vram_gib": 32.0}],
  "tp": 1,
  "slots": 16,
  "kv": {"pool_tokens": 524288, "used_tokens": 319812, "lent_tokens": null},
  "queue": {"running": 9, "waiting": 0, "limit": 64},
  "settings_file": "/srv/xenithium/flash-next.env",
  "preset": "Balanced",
  "exact": false,
  "inexact_settings": ["XEN_KV"],
  "api_keys": "off"
}
```

- `version` is the build's `git describe`; `commit` the commit in it (`null` when the build has none).
- `kv` is `null` for an engine without a shared KV pool. `lent_tokens` is `null`: the engine does not count the KV
  pages lent to experts yet.
- `queue.limit` is `XEN_MAX_QUEUE`, `null` when unlimited. `slots` and `tp` are `null` when the engine has no limit.
- `preset` is `XEN_PRESET_NAME` (`""` when unset), `settings_file` the `--settings` file (`""` without one).
- `inexact_settings` lists the settings set to a value whose output may differ from the default's (a quantised KV, a
  faster but not bit-equal kernel); `exact` is true when it is empty.
- `api_keys`: `off` (no `XEN_API_KEYS_FILE`), `optional` or `required` (the keys file's `require`).

## GET /xenithium/v1/config

Every setting the server read, with where its value came from.

```json
{
  "schema": "xenithium.config/1",
  "model": {"id": "qwen38-flash-next", "arch": "qwen38", "weights_id": "<64 hex digits>"},
  "settings": [
    {"key": "XEN_SLOTS", "value": "16", "source": "file", "resolved": "16"},
    {"key": "XEN_KV_POOL_TOKENS", "value": "auto", "source": "default", "resolved": null},
    {"key": "XEN_ADMIN_TOKEN", "value": null, "source": "env", "resolved": null}
  ],
  "settings_file": "/srv/xenithium/flash-next.env",
  "preset": "Balanced",
  "plan": {
    "cards": [{"index": 0, "pci": "0000:03:00.0", "usable_gib": 31.85,
               "parts_gib": {"weights": 6.94, "slot_state": 0.41, "buffers": 1.62, "hot_experts": 14.2, "kv_pool": 6.1, "reserve": 0.5}}],
    "kv_tokens": 524288,
    "hot_experts": 21094,
    "experts_total": 24576,
    "host": {"pinned_gib": 14.8, "cold_experts_gib": 6.8, "prefix_cache_gib": 6.0}
  }
}
```

- `source`: `file` (the settings file, the model's or the setup's file), `env`, `flag` or `default`.
- `resolved` is the value in effect; `null` for a secret and for `auto`, whose number the load picks and this list
  does not carry yet.
- A secret (`XEN_ADMIN_TOKEN`) is listed with `value` and `resolved` `null`; its value is never printed.
- `plan` is the memory plan the server computed for this start just before the load, the same one
  `xenithium-server --plan` prints, by card: `usable_gib` is the card's free VRAM read then (free VRAM after the
  load is `usable_gib` minus the parts), `parts_gib` what the load takes on each card (the plan sizes every card
  alike, for the tightest one). `weights` includes the drafters and adapters; `hot_experts` is 0 for a dense model.
  `host` is the host RAM pinned for the process's life: the cold experts, the embedding, the prefix cache.
  `kv_tokens` and `hot_experts` are the plan's figures; the load may end a little off them. `plan` is `null` behind
  `--stub`, and when the start had no plan (a line on the server's log says why).

## GET /xenithium/v1/stats

The cumulative counters and histograms; the events stream gives the same per interval.

```json
{
  "schema": "xenithium.stats/1",
  "t_ms": 1795447800000,
  "counters": {"prompt_tokens_total": 56912204, "prompt_tokens_computed_total": 19912204, "prefix_cache_hits_total": 37000000,
               "generation_tokens_total": 12300000, "num_preemptions_total": 2, "requests_finished_total": 1284,
               "requests_ended_total": {"stop": 1200, "length": 80, "abort": 4, "error": 0, "expired": 0}},
  "histograms": {"step_seconds": {"le": [0.001, 0.002], "counts": [0, 812], "sum_s": 7903.1, "count": 693301},
                 "queue_time_seconds": {}, "prefill_time_seconds": {}, "ttft_seconds": {}, "e2e_seconds": {}},
  "loop_seconds": {"prefill": 2214.8, "restore": 41.2, "decode": 7903.1, "idle": 1412.6},
  "decode_floor_ms": 5.36,
  "decode_floor_source": "spec",
  "spec": {"drafter": "mtp", "depth": 3, "positions": [{"position": 1, "drafted": 693301, "accepted": 471444}]},
  "prefix_cache": {"snapshots": 31, "host_gib": 18.4}
}
```

(The example shortens the lists.)

- `counters` holds every counter of `/metrics` under its metric name without the `vllm:` / `xenithium:` prefix.
  `prompt_tokens_total` = `prompt_tokens_computed_total` (prefilled by the model) + `prefix_cache_hits_total`
  (continued from the prefix cache); a recompute after a preemption counts as computed again.
  `prompt_tokens_by_source_total` is vLLM's `vllm:prompt_tokens_by_source_total{source}` as an object: `local_compute` +
  `local_cache_hit` (the prefix a parked slot's state or a snapshot continued) + `external_kv_transfer` (an offload record
  reloaded, from the RAM or the file-system tier) = `prompt_tokens_total`; each prompt token is counted once, when its prefill
  call ends, so a recompute after a preemption adds to `prompt_tokens_computed_total` only.
- Histogram `counts` are per bucket, not cumulative; the overflow bucket is `count` minus their sum.
  `step_seconds` is the wall time of each decode step (a speculative verify with its accept, or a plain step);
  `drafter_step_seconds` the wall time of the drafted pass of each speculative step that drafted (the accept's pass).
- `graph_cache` holds, per kind (`decode`, `drafter`, `prefill`, `verify`), the recorded step graphs' events:
  `recorded`, `evicted`, `rerecorded` (recordings of a shape that had been evicted before; counted in `recorded` too) and
  `resident` (held now). All kinds are present, zeros included; qwen38 fills them (its step, drafter and prompt-call graph
  caches), other models report zeros.
- `loop_seconds` splits the step thread's time: prefill calls, copying prefix-cache snapshots back (`restore`), decode
  steps with the loop's bookkeeping (`decode`), and waiting for requests (`idle`). The four add up to its run time.
- `spec` is `null` without a drafter; `positions[i].accepted` counts the steps whose draft at that position was
  accepted.
- `decode_floor_ms` is the time no decode step can beat: the bytes the lightest decode step reads on one card (one
  token, no drafts, an empty context: the dense weights a step reads and the routed experts one token takes, every
  expert counted as hot) over the card's read bandwidth. The bytes come from the arch's byte budget for this start's
  cards and settings, computed with the memory plan before the load. `decode_floor_source` says where the bandwidth
  comes from: `spec`, the card table's read figure for the card (the server takes no reading of its own). A real step
  reads more (its drafts, its other sequences, the KV of its context, a drafter's pass, experts read from host memory)
  and adds the kernels' own time, so `step_seconds` sits above the floor. Both are `null` when the start had no plan
  (and behind `--stub`).
- `prefix_cache.host_gib` is the pinned host RAM the snapshots held now take (snapshots x one snapshot's bytes over
  every card; 0 for a model whose snapshots keep nothing beside the KV pages); `null` without a prefix cache and
  behind `--stub`.

## GET /xenithium/v1/events?interval_ms=500

A server-sent events stream on one connection until the client closes it. `interval_ms` is 250 to 5000 (default 500;
values outside are clamped; a value that is not an integer gets 400). At most 32 streams at once; one more gets 503.
A comment line `: hb` follows 15 s without an event. Events, each `event: NAME` then `data: JSON`:

`state`, once on connect and on every change:

```json
{"schema": "xenithium.state/1", "t_ms": 1795447800000, "state": "draining", "idle": false, "detail": null}
```

`idle` turns true once a draining server has no request left (see drain).

`tick`, once per interval:

```json
{
  "schema": "xenithium.tick/1", "t_ms": 1795447800000, "interval_ms": 500,
  "step_ms": {"p50": 11.4, "p95": 13.0}, "decode_floor_ms": 5.36, "tokens_per_step": 2.31,
  "gen_tok_s": 1690.0, "prompt_tok_s": 2210.0, "prompt_cached_tok_s": 3960.0,
  "loop_s": {"prefill": 0.09, "restore": 0.002, "decode": 0.36, "idle": 0.048},
  "kv": {"pool_tokens": 524288, "used_tokens": 319812, "lent_tokens": null},
  "queue": {"running": 9, "waiting": 0, "limit": 64},
  "slots": [{"slot": 0, "request_id": "chatcmpl-9f2a", "state": "decode", "tokens": 41210, "context_tokens": 262144,
             "tok_s": 212.0, "tokens_per_step": 2.4, "ttft_ms": 310.0, "client": "agent-runner",
             "prefill_tokens": null, "prefill_total_tokens": null}]
}
```

- Rates, `loop_s` and the step percentiles cover the interval since the last tick. `step_ms` and `tokens_per_step`
  are `null` with no decode step in it; the percentiles are read from the `step_seconds` buckets. `decode_floor_ms`
  is the stats' floor (the same in every tick; `null` when not known).
- `slots` lists the occupied slots, `state` `prefill` or `decode`. `tokens` is the positions on the slot,
  `context_tokens` the most the request may use, `prefill_tokens` / `prefill_total_tokens` the prompt prefilled so
  far and its length while prefilling. `request_id` and `client` are `null` for a client that is not an admin.

`alert`, when one is raised or cleared, and each active one on connect:

```json
{"schema": "xenithium.alert/1", "t_ms": 1795447320000, "id": "kv-preempt", "active": true, "level": "warn",
 "code": "kv_preempted", "text": "The KV pool ran out of room ...", "setting": "XEN_KV_POOL_TOKENS"}
```

Codes: `kv_preempted`, `queue_full`, `queue_deadline` (raised when their counter moves, cleared after 60 s without a
new one) and `host_ram_low` (level `error`, while it lasts).

`request`, to admins only, one per finished request: the record of `requests` below.

The step thread publishes its counters and slots under the lock it already takes for its counters each step; the
server's own thread builds the JSON.

## GET /xenithium/v1/requests?since_ms=&limit= (admin)

The last 1,000 finished requests, oldest first.

```json
{
  "schema": "xenithium.requests/1",
  "requests": [{"id": "chatcmpl-9f2a", "finished_at_ms": 1795447799200, "client": "agent-runner",
                "prompt_tokens": 1872, "cached_tokens": 1198, "completion_tokens": 118,
                "queue_ms": 4, "ttft_ms": 310, "e2e_ms": 906, "steps": 49, "tokens_per_step": 2.4, "finish": "stop"}]
}
```

- `since_ms` (exclusive) keeps the requests finished after it; `limit` (1 to 1000, default 100) the newest of them.
  A bad value gets 400.
- `id` is the response's id; `cached_tokens` equals the response's `usage.prompt_tokens_details.cached_tokens`.
- `client`: the name of the request's API key; else its `X-Xenithium-Client` header when it carries the admin token
  (letters, digits and `. _ @ : -`, at most 64 characters); else the peer address.
- `ttft_ms` includes `queue_ms` (each `null` when the request never got that far); `steps` are the engine steps that
  gave the request tokens (`tokens_per_step` is `null` without one); `finish` is `stop` (tool calls too), `length`,
  `abort` or `error` (a request that waited past the queue timeout too).

## POST /xenithium/v1/drain (admin)

Before a restart: from now on new generation requests (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`,
`/v1/audio/speech`) get
503 with `Retry-After` (the seconds left until the deadline); running and waiting ones finish. Body (optional):
`{"timeout_s": 120}`, 1 to 3600, default 120; anything else gets 400. Answer 202:

```json
{"schema": "xenithium.drain/1", "state": "draining", "running": 9, "waiting": 0, "deadline_at_ms": 1795447920000}
```

A second call answers the same and keeps the first deadline. The events stream sends `state` `draining`, then a
`state` with `"idle": true` once no request is left. The server does not stop by itself, and the deadline does not
end running requests: whoever drains it stops it (the console's launcher when idle or at the deadline).

## GET and POST /xenithium/v1/control (admin)

What can be changed while the server runs. Only with `XEN_RUNTIME_CONTROL=1`; without it the path is unknown (404).

```json
{
  "schema": "xenithium.control/1",
  "revision": 3, "applied_revision": 3,
  "schedule": {"prefill_stall_ms": {"value": 50, "start": 100}, "prefill_part_ms": {"value": 12, "start": 12}},
  "speculation": {"enabled": true, "max_draft_tokens": 7, "limit": 7},
  "expert_exchange": null,
  "kv_pool": null, "vision_tower": null, "kv_offload": null,
  "unavailable": {"expert_exchange": "off (every expert is in VRAM)", "kv_pool": "not changeable while serving in this version"}
}
```

(The example shortens `unavailable`: it has the reason for every section that is `null`.)

A `POST` names what to change and leaves the rest: `{"speculation": {"enabled": false}}`. It is taken whole or not at all.

| key | values | from when |
|---|---|---|
| `schedule.prefill_stall_ms` | 0 to 60000, `null` = the start's value (`XEN_PREFILL_STALL_MS`) | the next prompt call |
| `schedule.prefill_part_ms` | 0 to 60000, `null` = the start's value (`XEN_PREFILL_PART_MS`) | the next prompt call; one that runs in parts keeps its parts |
| `speculation.enabled` | `true`, `false` | the next decode step |
| `speculation.max_draft_tokens` | 1 to `limit`, `null` = `limit`: the most drafts a request verifies per step | the next decode step |
| `expert_exchange.paused` | `true`, `false` | the next round; one that started is finished |

- The answer is 202 with the state above. The engine takes the change between two steps: it has, once `applied_revision`
  reaches the `revision` of the answer. An idle engine takes it at once.
- A body that is not valid, a key the server does not know and a value out of range get 400; a section that is `null` gets
  409 with its reason. `param` names the key.
- `enabled: false` stops every kind of draft (the drafter's, the lookup's, a grammar's). The drafter stays loaded and follows the
  requests, so `true` drafts again at once.
- While the exchange is paused no expert moves, and the reads made meanwhile do not count when it goes on.
- No change alters the tokens of a reply, and none outlives the process: the next start uses the settings.

## Additions to the OpenAI API

- Cached prompt tokens: `usage.prompt_tokens_details.cached_tokens` on `/v1/chat/completions` and `/v1/completions`
  (the body, and the final chunk of a stream with `stream_options.include_usage`), and
  `usage.input_tokens_details.cached_tokens` on `/v1/responses`: the request's own prompt tokens continued from the
  prefix cache.
- Request timings: a top-level `timings` object beside `usage` (the shape llama-swap's activity table reads) on
  `/v1/chat/completions` and `/v1/completions` (the body; streamed, the last chunk before `[DONE]`: the usage chunk
  with `stream_options.include_usage`, else the last choice's finishing chunk) and on `/v1/responses` (in the response
  object; streamed, also at the top of the `response.completed` event). Absent when the request produced no token.
  One object per request: with `n` > 1 the counts sum over the choices and the times run from the earliest first
  token to the latest last one.

  - `cache_n`: prompt tokens continued from the prefix cache (the usage's `cached_tokens`); `prompt_n`: the prompt
    tokens computed (`prompt_tokens - cache_n`).
  - `ttft_ms`: from the request's hand-over to the engine (once it is parsed and tokenized, its images fetched and
    decoded) to its first token. `prompt_ms`: the same less the wait for a slot, i.e. from admission to the first
    token; with image input on, the image encoder runs in it. A request preempted and recomputed keeps the recompute
    in `prompt_ms`.
  - `predicted_n`: the usage's `completion_tokens`; `predicted_ms`: from the first token to the last.
    `predicted_per_second` counts the tokens after each choice's first (the first belongs to the prompt).
  - A rate is `0` when its time or its token count is 0 (no prompt token computed, a single token generated).
  - `draft_n` / `draft_n_accepted`, only when speculative steps checked drafts: the draft tokens checked and accepted
    (drafter and lookup together, as `vllm:spec_decode_num_draft_tokens_total` and
    `vllm:spec_decode_num_accepted_tokens_total` count them).
  - Times are milliseconds on the server's clock, taken when the engine's tokens reach the server's thread.
- `GET /v1/models/{id}` carries `arch` and `weights_id`: the SHA-256 over the model folder's `config.json` and each
  `*.safetensors` file's name, size and header, so the same files give the same id whatever their modification time
  (`null` behind `--stub`).
- A streamed chat request with `"xenithium": {"trace": true}` gets, on each chunk with tokens,
  `"xenithium": {"step": 4, "drafted": 3, "accepted": 2, "source": "draft", "logprob": -0.41, "t_ms": 412.6}`: the
  engine step that made the tokens, the drafts it checked and accepted, and whether the chunk's tokens are accepted
  drafts (`draft` or `lookup`) or the model's own (`model`). A step with accepted drafts sends them and the model's
  token as separate chunks; the text is the same as without the trace. `logprob` is the summed logprob of the step's
  tokens of that source (the same on each of their chunks), `null` unless the request asks for `logprobs` (the
  trace makes the engine compute none of its own). `t_ms` is the time since the request's first token, when the
  server got the step's tokens. `xenithium` that is not an object, or a `trace` that is not a boolean, gets 400.
- `/metrics` adds `xenithium:loop_seconds_total{phase="prefill|restore|decode|idle"}`, the `xenithium:step_seconds`
  histogram, `xenithium:prompt_tokens_computed_total` and, when the decode floor is known, the gauge
  `xenithium:decode_floor_seconds` (the stats' `decode_floor_ms` in seconds; absent otherwise), the
  `xenithium:drafter_step_seconds` histogram, and for every `kind` (`decode`, `drafter`, `prefill`, `verify`; zeros
  included) the counters `xenithium:graph_recorded_total`, `xenithium:graph_evicted_total`,
  `xenithium:graph_rerecorded_total` and the gauge `xenithium:graphs_resident`.
- The Han mask (`XEN_CJK_MASK` 1, off by default): a request may send `cjk_mask` (a boolean, 0 / 1 or one of `true`, `false`,
  `on`, `off`, `yes`, `no`; also inside `vllm_xargs`, as the vLLM line takes it; anything else gets 400 with
  `param: cjk_mask`) and it wins over `XEN_CJK_MASK_DEFAULT`. With `true` the target's picks of that request never take a
  token that holds a Han character; the device still picks (no host copy of the logits). With `auto`, a chat request is
  masked unless the user's latest message, in the user's own words (blocks an agent client injects into the turn are cut
  first), carries Han or kana or asks in words for Chinese or Japanese (kanji are Han characters), or the request's own output
  format (enum and const values, choices, property names) holds Han; earlier turns, system and developer turns and tool rows never count. A
  `/v1/completions` request in `auto` is masked unless its prompt's text holds Han. An output format or an offered tool that holds Han
  lifts the mask; with the request's own `cjk_mask` true it gets 400. `/metrics` adds
  `xenithium:cjk_mask_requests_total`, `xenithium:cjk_mask_off_total{rule="explicit|default-off|auto-latest-user-han|auto-asked-chinese|auto-prompt-han|auto-latest-user-kana|auto-asked-japanese|auto-format-han"}`
  and the gauge `xenithium:cjk_mask_denied_ids`; the log names the rule of an unmasked request (never its text), at most five lines per ten seconds.
  With the mask off at the launch the field is checked and ignored.

- Runtime control (`--enable-runtime-control`, admin routes; vLLM's names): `GET /runtime_control` reads the KV pool and the drafter
  (`spec`: `enabled`, `num_speculative_tokens` now, `num_speculative_tokens_max` = the number the engine started with, and the
  acceptance counted since the last reset). `POST /runtime_control/spec.set` takes `num_speculative_tokens` (0 up to the start
  number), `enabled` (false = no drafts, the drafter stays loaded, true restores them at once) and `reset_stats` (zeroes that
  readout; `/metrics` stays monotonic); an unknown key or a wrong type is 400, an engine started without a drafter or a number above
  the start one is 409 with `reason` (and `restart_required`). The change lands at the next engine step. `GET /runtime_control/schema`
  lists the verbs, their parameters (`live`, `value`, `restart_reason`; `no_effect` names what overrules a setting now, in a verb's reply too) and the per-request fields. `/xenithium/v1/stats` `spec`
  carries `enabled`, `tokens_now` and `tokens_max`.
  The other verbs take vLLM's names and apply between two engine steps (the engine thread reads those fields in every loop); a body that
  is no object, a wrong type or a number out of range is 400, a refusal (this engine, now) 409 with `reason` and `restart_required`
  where only a restart with other flags gets there. The reply is `{"ok", "op", "changes": {name: [before, after]}, "<part>": state}`.
  `GET /runtime_control[?only=kv,spec,sched,defaults,eplb,debug]` reads every part the engine has; `/runtime_control/schema` lists a verb
  only when its part is there.
  - `sched.set`: `max_num_active_seqs` (1 to the loaded slots: requests above a lower cap finish, new ones wait), `max_num_scheduled_tokens`
    (alias `max_num_batched_tokens`; the loop's token budget, 0 = off), `long_prefill_token_threshold`, `max_num_partial_prefills`,
    `prefill_stall_ms`, `prefill_part_ms`, `max_decode_gap_ms`, `prefill_merge`: the knobs of the prefill / decode balance, sweepable without
    a restart. A cap above the loaded slots is a restart (`--slots`).
  - `defaults.set` / `defaults.state`: `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `presence_penalty`, `frequency_penalty`
    (what a request that sends none gets), `thinking_token_budget` (the engine's), `cjk_mask_default` (`auto`, `on`, `off`; a server without
    `--cjk-mask` answers 409 restart_required). `null` returns a setting to its start value; the whole body is checked before anything changes.
  - `kv.set`: `grow_floor_mib` (what a KV grow keeps free per card, never below the step graphs' room), `lend_park_s`, `lend_pressure`
    (`kv`, `lru`, `idle`), `lend_grace_s`. `release_chunk_mib` and `lend_keep` are not live (409, restart_required, with the reason).
    `store_policy` (`fast`, `ahead`, `evict`) and `store_after_requests` (1 or more) steer the KV offload tier (`--kv-store-policy`, `--kv-store-after-requests`):
    `fast` copies nothing at eviction or preemption (a sequence already in the tier reloads, any other is prefilled again); `ahead` also copies a parked
    sequence in the background from its Nth request on (a request that continues the state the one before left; a one-shot prompt is never copied);
    `evict` copies at eviction and preemption and waits for the pages the copy holds. A switch applies to the next park, eviction or preemption; copies
    already made or in flight stay. Counters: `xenithium:kv_offload_store_copies_total{when}`, `xenithium:kv_offload_store_skipped_total`,
    `xenithium:kv_offload_evictions_total{copy}`, `xenithium:kv_offload_reloads_total`, `xenithium:kv_store_policy_info`.
  - `debug.set` / `debug.state`: `{"part": P, "on": true, "duration_s": S, "count": N}` for `pf_log` (prefill calls), `req_log`, `spill_log`,
    `eplb` (one line per round that moves experts), and `pf_profile` with `"mode"` 1, 2 or 3 (count = prefill calls; the mode is latched at the
    start of each call, so it changes between calls; modes 2 and 3 need an engine started with `XEN_PF_PROFILE` set, else 409 restart_required).
    A part switches itself off after `duration_s` (default 120) or `count` lines (default 200), whichever comes first, and says so in the log.
  - `eplb.set`: `step_interval`, `window_size`, `max_moves_per_rank` (up to the spare blobs set aside at load), `move_min_gain`,
    `tier_hysteresis`, `round_mib`, `log_balancedness`; `eplb.pause` / `eplb.resume` (the load keeps being measured), `eplb.rearrange` (a round at
    the next step boundary), `eplb.save` (the ranking file now), `eplb.load` (`path` in the ranking file's folder, `rearrange`: restart the
    measured load from a ranking), `eplb.state`. Only with the expert exchange on (`--expert-exchange on` is the planner; vLLM's `--enable-eplb`
    changes nothing here).
- The vision tower's placement (`--vision 1 --vision-tower dynamic` or `host`, qwen38; vLLM's names): `GET /runtime_control` `tower` reads it
  (`dynamic` false on an engine whose tower is on the cards for good; else `policy`, `place` host or card (where the tower's card copy
  is), `encode` card or host (where the next image is encoded), `host_threads`, `host_weight_bytes`, `phase` steady, uploading or
  releasing, `bytes_per_card`, `host_bytes`, the promotion, demotion and failed-promotion counts, the last promotion's `last_room_ms`
  and `last_upload_ms`, `idle_s`, `last_error`). `POST /runtime_control/tower.set` takes `policy` (`dynamic`: host memory until an
  image prompt needs it, `card`: on the cards for good, `host`: the CPU encodes and the cards hold nothing of the tower), `demote_idle_s`
  (>= 0, default 1800, or `--vision-tower-idle-s`), `card_reserve_mib` (>= 0, default 128: room asked of the KV pool on top of the
  weights) and `host_threads` (1 to 4096, default `--vision-tower-threads`); `tower.promote` and `tower.demote` move it now (409 when it
  is already there, under policy card for the demote, under policy host for the promote, or with an image encode under way). A start with
  `dynamic` or `host` switches among all three policies while serving; one with `card` has no host copy of the weights and answers 409
  with `restart_required`. `policy host` is 409 with the reason when the process has no oneDNN CPU engine (no SYCL CPU device: the OpenCL
  CPU runtime, `libintelocl.so`, through an ICD file or `OCL_ICD_FILENAMES`) or no pinned host copy. An encode ends where it began: images
  in flight when the policy changes finish on the old placement, and the cards' copy goes back to the KV pool (as `dynamic`'s idle
  release does) once the last encode on it ends. An image prompt that arrives while the tower is in host memory under `dynamic` waits for
  the KV pool's room and the upload and is then served; it is never failed for it (a pool held by running requests, or a fixed pool
  without the free VRAM, holds the prompt and the retry comes a second later). The engine thread does the move between steps, so the
  streams pause for the upload. Under `host` an image prompt waits for the CPU encode (seconds), which runs on a worker thread of its
  own beside the decode steps; one image at a time. `/metrics`: `xenithium:vision_tower_resident`, `..._host_encode`, `..._host_threads`,
  `..._host_weight_bytes`, `..._bytes_per_card`, `..._promotions_total`, `..._demotions_total`, `..._failed_promotions_total`,
  `..._upload_seconds`, `..._room_seconds`.
- Per request: `xen_speculative` (a boolean at the top level of a chat, completions or responses request, or inside `vllm_xargs`;
  anything else gets 400 with `param: xen_speculative`, both spellings 400): `false` = the request is not drafted for. vLLM has no
  per-request speculative setting (its `SamplingParams` and request schemas carry none), so this is Xenithium's own field. The request
  decodes one row a step; in a batch where the others draft it runs a one-row segment beside their wider ones when the engine runs
  unequal segments (the default for a model that takes them), else the batch's steps run one row for everyone while it is in them. The
  drafter follows the request's tokens meanwhile; a lookup draft (`--lookup`) needs every request of the step to draft, so the step
  goes without it. With no drafter the field is checked and ignored.

## vLLM names

Where this engine has a native name, it stays the canonical one and vLLM's is accepted with the same meaning; a name that
is new on this engine is vLLM's; metrics keep vLLM's series names (one name per series, no duplicates); where the meaning
differs there is no alias. Two spellings of one setting or field in one command line, settings file, environment or
request are refused, naming both. Only the names this engine's clients and serving definitions use are aliased.

| native | vLLM spelling, same meaning |
| --- | --- |
| `--slots` | `--max-num-seqs` |
| `--context` | `--max-model-len` (a plain token count: no `32k`) |
| `--tp` | `--tensor-parallel-size`, `-tp` |
| request `cjk_mask` | `vllm_xargs.cjk_mask` |
| request `guided_json` | `structured_outputs.json` |
| request `guided_choice` | `structured_outputs.choice` |

The flag aliases show beside the native flag in `--help` and in `server-env.md`; the explicit command line prints the
native one. A request with both spellings gets 400, `"cjk_mask and vllm_xargs.cjk_mask are the same request field: send
one"`. The names that are already vLLM's (`--served-model-name`, `--chat-template`, `--host`, `--port`, `--model`, `--max-num-batched-tokens`, `--max-num-partial-prefills`,
`--long-prefill-token-threshold`, `top_k`, `min_p`, `repetition_penalty`, `logprobs`, `prompt_logprobs`, `return_tokens_as_token_ids`,
`chat_template_kwargs`, `reasoning_effort`, `thinking_token_budget`) need no alias.

Not aliased, the meaning differs: `--kv-cache-dtype` (vLLM's dtypes, not `--kv`'s layouts), `--enable-prefix-caching` (a block cache; `--prefix-cache`
keeps sequence-state snapshots), `--scheduling-policy` (`--queue-policy fifo|sjf`), `--api-key` (`--api-keys-file`,
`--admin-token`), `--allowed-origins` (a list; `--cors-origin` is one origin), `--language-model-only` (`--vision 0`),
`--speculative-config` (the drafter flags).
- On two and four cards `/metrics` has `xenithium:wire_timeouts_total{wire="..."}`, the waits between the cards that ran
  into their limit, by wire, and `xenithium:wire_recomputed_requests_total`, the requests computed again because of one.
  The rows of such a call are thrown away; its requests start again from their prompt and the tokens already sent, and end
  with an error the eighth time. The server log names the wire, the card and the slots.
- With image input on (`XEN_VISION=1`), `/metrics` also has the image counters (absent with it off, and not in the
  stats' `counters`): `xenithium:vision_images_total` (images and video frames sent, repeats included),
  `xenithium:vision_cache_hits_total` (found held already: not encoded again), `xenithium:vision_encoded_total`,
  `xenithium:vision_evicted_total`, `xenithium:vision_encode_seconds_total` (the vision encoder's wall time; beside
  decoding streams it runs in parts of about `--prefill-part-ms` with a decode step between them, else whole), `xenithium:vision_build_seconds_total` (of it, the
  encoder's kernels built for an image size not seen before), the same three split by where the tower ran each image
  (`xenithium:vision_encoded_by_placement_total`, `xenithium:vision_encode_seconds_by_placement_total` and
  `xenithium:vision_build_seconds_by_placement_total`, label `placement="card|host"`: the cards' or the host CPU's own time per image, summed; on the
  host the build time is oneDNN's primitives for new image sizes and the first image's fp32 weights) and
  `xenithium:vision_host_seconds_total{part="fetch|decode|resize|patchify|hash"}` (host time before the encoder; it
  lengthens only its own request's time to first token). The server log has one line per prompt-processing call
  that encodes images: their size, patches and tokens, the encoder's time per card, and the host time by part.
