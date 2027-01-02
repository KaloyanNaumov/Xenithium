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
- Histogram `counts` are per bucket, not cumulative; the overflow bucket is `count` minus their sum.
  `step_seconds` is the wall time of each decode step (a speculative verify with its accept, or a plain step).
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
  "kv_pool": {"tokens": {"value": 262144, "start": 524288}, "floor": 32768},
  "vision_tower": null, "kv_offload": null,
  "unavailable": {"expert_exchange": "off (--expert-exchange off)", "vision_tower": "not changeable while serving in this version"}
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
| `kv_pool.tokens` | `floor` to the start's size, `null` = that (rounded up to 64) | when no sequence holds a page past it and its memory holds experts |

- The answer is 202 with the state above. The engine takes the change between two steps: it has, once `applied_revision`
  reaches the `revision` of the answer. An idle engine takes it at once. A smaller KV pool can take until running requests end.
- A body that is not valid, a key the server does not know and a value out of range get 400; a section that is `null` gets
  409 with its reason. `param` names the key.
- `enabled: false` stops every kind of draft (the drafter's, the lookup's, a grammar's). The drafter stays loaded and follows the
  requests, so `true` drafts again at once.
- While the exchange is paused no expert moves, and the reads made meanwhile do not count when it goes on.
- `kv_pool.tokens` (qwen38 with experts in host memory and `XEN_KV_LEND` on) gives the pool's memory past that size to experts, until it
  is raised. KV lending does that with idle pages by itself, but gives them back to the next request that wants them and takes
  them again only when the server is idle. Up to the start's size only: the load left nothing above it. `XEN_KV_LEND_KEEP` is the floor.
- With a smaller pool fewer requests run at once: the others wait or are preempted, as with any pool of that size, and no
  reply is cut. A request longer than the pool gets what it needs while it runs; `max_model_len` stays. Cached conversations past
  the size leave at once: to host memory with `XEN_KV_HOST_GIB`, where a request that has to give way waits too; without it they
  are dropped. `kv_cache_usage_perc`, `kv_pool_tokens` in `/metrics`, `/v1/models` and `stats` follow.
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
  `xenithium:decode_floor_seconds` (the stats' `decode_floor_ms` in seconds; absent otherwise).
- On two and four cards `/metrics` has `xenithium:wire_timeouts_total{wire="..."}`, the waits between the cards that ran
  into their limit, by wire, and `xenithium:wire_recomputed_requests_total`, the requests computed again because of one.
  The rows of such a call are thrown away; its requests start again from their prompt and the tokens already sent, and end
  with an error the eighth time. The server log names the wire, the card and the slots.
- With image input on (`XEN_VISION=1`), `/metrics` also has the image counters (absent with it off, and not in the
  stats' `counters`): `xenithium:vision_images_total` (images and video frames sent, repeats included),
  `xenithium:vision_cache_hits_total` (found held already: not encoded again), `xenithium:vision_encoded_total`,
  `xenithium:vision_evicted_total`, `xenithium:vision_encode_seconds_total` (the vision encoder's wall time; it runs
  inside prompt processing, so no other request steps meanwhile), `xenithium:vision_build_seconds_total` (of it, the
  encoder's kernels built for an image size not seen before) and
  `xenithium:vision_host_seconds_total{part="fetch|decode|resize|patchify|hash"}` (host time before the encoder; it
  lengthens only its own request's time to first token). The server log has one line per prompt-processing call
  that encodes images: their size, patches and tokens, the encoder's time per card, and the host time by part.
