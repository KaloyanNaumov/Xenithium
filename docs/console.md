# The web console

The web console is Xenithium's control panel in a browser. From it you launch a model, change its settings and check
the memory plan before a launch, watch the server work (speed, streams, KV pool), see what the power costs, manage
the API keys clients use, run benchmarks and experiments, and chat with the model.

It is the launcher (`xenithium-launch`) in browser form: it runs on the machine with the cards, starts and stops
`xenithium-server` the same way the terminal launcher does, and reads and writes the same settings files. Nothing in
it needs the internet; the browser only talks to the console.

```
browser  ──>  console (xenithium-launch --web, port 8800)  ──>  xenithium-server (the model, port 8000)
```

- [Quick start](#quick-start)
- [Building it](#building-it)
- [Starting, stopping, restarting](#starting-stopping-restarting)
- [Opening it from another computer](#opening-it-from-another-computer)
- [Keys: sign-in, API keys, admin token](#keys-sign-in-api-keys-admin-token)
- [Using the console, screen by screen](#using-the-console-screen-by-screen)
- [Where things are kept](#where-things-are-kept)
- [When something goes wrong](#when-something-goes-wrong)

## Quick start

On the machine with the cards, in the project folder:

```bash
scripts/install-deps.sh            # once: the compiler and the GPU runtime (README.md, "Quick Start")
scripts/build-console.sh           # builds the console and the server
scripts/console.sh start           # starts the console in the background
```

The first `start` makes `console.env`, the console's settings file, with a new random sign-in token, and prints the
addresses to open: `http://<this machine's address>:8800/` from any computer on the network,
<http://127.0.0.1:8800/> on the machine itself. The browser asks for the token once; `scripts/console.sh token`
prints it whenever you need it.

To launch a model: open **Configure**, pick the model at the top, check that the memory plan says it loads, and press
**Launch**. **Serve** shows it loading, then serving. To change models: **Stop** on Serve, pick the other model in
Configure, **Launch**.

## The console's settings: console.env

Everything the console needs before it starts is in one file in the project folder, `console.env`. The first
`scripts/console.sh start` makes it from `console.env.example` (readable by you only, never committed). Edit it with
any editor, then `scripts/console.sh restart`.

| Setting | Meaning | Made with |
|---|---|---|
| `XEN_CONSOLE_ADDR` | Where it listens: `0.0.0.0:8800` = the whole network, `127.0.0.1:8800` = this machine only | `0.0.0.0:8800` |
| `XEN_CONSOLE_TOKEN` | The sign-in token (16 to 256 printable characters, no spaces, 6+ different ones) | a random one |
| `XEN_CONSOLE_AUTH` | `off` = no sign-in at all (a network you fully trust only) | empty |
| `XEN_CONSOLE_HOSTS` | Host names you open it by, comma separated (`gpu-box,gpu-box.lan`) | empty |
| `XEN_ADMIN_TOKEN` | The model server's admin token ([below](#admin-token-of-the-server)) | empty |

A setting exported in the shell wins over the file (`XEN_CONSOLE_ADDR=127.0.0.1:9000 scripts/console.sh start`).
Settings that come from the file or the shell are shown on the Keys screen but cannot be changed there: the file is
where they live. The API keys clients use are not in `console.env`: they have their own file,
[`models/console/keys.json`](#the-api-keys-file).

## Building it

```bash
scripts/build-console.sh               # xenithium-launch (with the app inside) and xenithium-server
scripts/build-console.sh --no-server   # xenithium-launch only, when the server is built already
```

What the script does:

1. Finds Node.js 20.19+ or 22.12+. Node.js is needed only to build the browser app, never to run the console. It
   looks, in this order, at `XEN_NODE_DIR` (a Node.js folder), `node` on your `PATH`, and `.cache/node/current` (a
   copy it downloaded before).
2. When there is none, it offers to download the current Node.js 24 LTS for Linux x64 from nodejs.org into
   `.cache/node/` inside the project, checked against nodejs.org's published SHA-256 sums. Nothing is installed
   system-wide. `--yes` answers yes without asking (for scripts).
3. Points the build (`build/`, the same folder `scripts/build-host.sh` uses) at that Node.js and builds
   `xenithium-launch`, which builds the app and puts it inside the binary, then `xenithium-server`. The server's first
   build takes several minutes; later builds only rebuild what changed.

After a `git pull`, run it again: it rebuilds only what changed, the app included. Then
`scripts/console.sh restart` to run the new build.

A `xenithium-launch` built without Node.js still runs, but shows a page saying the app is not built in.
`scripts/console.sh start` warns about it. Run `scripts/build-console.sh --no-server` to fix it.

Building by hand instead: configure `build/` with `-DXENITHIUM_NPM=/path/to/npm` (and `-DXENITHIUM_NODE=/path/to/node`
when node is not on `PATH`), then build the `xenithium-launch` target. docs/launcher.md, "Web console", lists every
build option.

## Starting, stopping, restarting

`scripts/console.sh` runs the console in the background, so it keeps running after you close the terminal or log out
of an SSH session.

| Command | What it does |
|---|---|
| `scripts/console.sh start` | Starts it on `console.env`'s address and prints the addresses to open |
| `scripts/console.sh start 127.0.0.1:8800` | Starts it on another address this time (`console.env` unchanged) |
| `scripts/console.sh stop` | Stops it |
| `scripts/console.sh restart` | Stops it and starts it again (after editing `console.env` or a rebuild) |
| `scripts/console.sh status` | Is the console running, its addresses, and is a model server running |
| `scripts/console.sh token` | Prints the sign-in token from `console.env` |
| `scripts/console.sh logs` | Its last 50 log lines; `logs -f` follows them (Ctrl-C ends following, not the console) |
| `scripts/console.sh open` | Opens it in this machine's browser |
| `scripts/console.sh run` | Runs it in the foreground instead; Ctrl-C stops it |
| `scripts/console.sh stop-server` | Stops the model server (as **Stop** on Serve does); `--force` kills it at once |
| `scripts/console.sh help` | This list |

`start` waits until the console answers. When it cannot start (the port is taken, a wrong address, network access
with neither a token nor `XEN_CONSOLE_AUTH=off`), it prints the reason from its log and exits with an error.

**The model keeps serving when the console stops.** Stopping or restarting the console never stops the model server:
clients keep being served, and the next console start finds the running server again and shows it. To stop the model,
press **Stop** on the Serve screen, or run `scripts/console.sh stop-server`. A stop lets running replies finish (up to
a minute) before the server exits.

The console and the terminal launcher (`scripts/launch.sh`) share their state: a server either one started is seen,
restarted and stopped by the other.

### Starting it with the machine

The console can run as a systemd user service, so it starts when the machine boots. Create
`~/.config/systemd/user/xenithium-console.service`, with your project folder in `ExecStart`:

```ini
[Unit]
Description=Xenithium web console

[Service]
ExecStart=/home/you/xenithium-beta/scripts/console.sh run
Restart=on-failure
# Stopping the console leaves a model server it launched running (without this, systemd stops it too).
KillMode=process

[Install]
WantedBy=default.target
```

```bash
systemctl --user daemon-reload
systemctl --user enable --now xenithium-console   # start it now and at every login
loginctl enable-linger "$USER"                     # also at boot, before anyone logs in
systemctl --user status xenithium-console          # is it running
journalctl --user -u xenithium-console -f          # its log
systemctl --user restart xenithium-console         # restart; stop / disable to stop it
```

Under systemd, use `systemctl --user` to start, stop and restart it, not `scripts/console.sh start` / `stop`.
`run` reads `console.env` like `start` does (run `scripts/console.sh start` once by hand first, so the file and its
token exist).

## Opening it from another computer

With the `console.env` the first start makes, the console listens on every network interface (`0.0.0.0:8800`) and
asks for the token. `start` and `status` print the address other computers open (`http://192.168.0.120:8800/`, say).
Open it, paste the token (`scripts/console.sh token`), and that browser stays signed in for its session.
**Sign out of this browser** on the Keys screen ends it. After 5 wrong tokens from one address, each further try
waits a second longer (up to 30 s).

It does not open from another computer?

- Check it listens on the network: `scripts/console.sh status` prints "from other computers: ...". If not,
  `XEN_CONSOLE_ADDR` in `console.env` says `127.0.0.1`: set it to `0.0.0.0:8800` and `scripts/console.sh restart`.
- A firewall on the machine may block the port: with ufw, `sudo ufw allow 8800/tcp`.
- Opening it by a host name (`http://gpu-box:8800/`) rather than an address gives "421": add the name to
  `XEN_CONSOLE_HOSTS` in `console.env` and restart.

Other ways:

- **This machine only**: `XEN_CONSOLE_ADDR=127.0.0.1:8800`. From another computer, an SSH tunnel then reaches it
  without exposing anything: `ssh -L 8800:127.0.0.1:8800 you@gpu-machine` and open <http://127.0.0.1:8800/> there.
- **No sign-in at all** (a network you fully trust only): `XEN_CONSOLE_AUTH=off`. Anyone who reaches the address
  can then launch and stop models and change settings.

Without a token and without `XEN_CONSOLE_AUTH=off`, the console refuses to listen beyond this machine and says why.

## Keys: sign-in, API keys, admin token

The **Keys** screen (side menu, Set up) has three parts. A part whose value comes from `console.env` (or the shell)
shows it but cannot change it there: edit `console.env` and restart the console.

### Sign-in to this console

Whether the console asks browsers for a token, and which ([the previous section](#opening-it-from-another-computer)).
With `XEN_CONSOLE_TOKEN` in `console.env` it is that token. Started on `127.0.0.1` without one, the Keys screen can
set a token instead; it keeps only a salted hash of it.

### API keys of the server

These are the keys clients of the model server (your apps, agents, scripts) send as
`Authorization: Bearer <key>` on the OpenAI-compatible API (`/v1/chat/completions` and the rest). Manage them on the
Keys screen or [in their file](#the-api-keys-file); both are the same list.

- **Add key**: give it a name (the app, the person: `agent-runner`), then type your own key or generate one. The key
  is shown **once**: copy it then. Only its hash is kept, so it cannot be shown again; a lost key is deleted and
  replaced. The screen also shows a `curl` command to try it.
- **On / off**: a key switched off is refused until it is switched on again.
- **Delete**: the key stops working within a second.
- **Ask every client for a key**: off, keys are optional: requests without a key are served too, and keys only name
  the client in Power and cost. On, every request to `/v1/...` needs a key that is on (from this machine too);
  `/health` never needs one. At least one key must exist before it can be turned on.
- Each key's requests and cost today are listed next to it, and per client on Power and cost.

The server re-reads the keys within a second of every change, from the screen or the file: adding, switching off,
deleting and requiring keys never needs a restart. (A server the console launches always watches the keys file; one
started some other way, with no `XEN_API_KEYS_FILE` in its settings, reads no keys until it is restarted from the
console.)

### The API keys file

`models/console/keys.json` (made empty by the first `scripts/console.sh start`, readable by you only) holds the API
keys. Write keys into it by hand when that suits you better than the screen; `keys.example.json` in the project
folder is a starting point:

```json
{
  "format": "xenithium.keys/1",
  "require": false,
  "keys": [
    { "name": "my-app", "key": "replace-me-with-a-long-random-key-1", "enabled": true },
    { "name": "my-agent", "key": "replace-me-with-a-long-random-key-2", "enabled": true }
  ]
}
```

- `name`: who uses the key (letters, digits, dots, dashes, underscores); it names the client in Power and cost.
- `key`: the key itself, at least 16 characters. A random one: `openssl rand -base64 32`.
- `enabled`: `false` turns the key off (default `true`).
- `require`: `true` = every request needs a key, as **Ask every client for a key** does.

Save the file and the server takes it within a second. Keys added on the screen are stored as `sha256` (the key's
hash) with an `id` and a `hint`, and the next change made on the screen stores hand-written keys the same way, so the
file no longer holds them in plain text. A file that does not read (a missing comma) is refused with its reason on the
Keys screen, and the server keeps the keys it read before.

Calling the server with a key:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer xen-..." -H "Content-Type: application/json" \
  -d '{"model": "flint", "messages": [{"role": "user", "content": "Hello"}]}'
```

### Admin token of the server

The model server's own token (`XEN_ADMIN_TOKEN`) for its admin endpoints (the requests log, drain before a restart).
The console sends it on its own calls; browsers never see it. Set it here (type one or generate one), and the server
takes it at its next start; until then the screen says the running server still has the earlier one. With it, Chat,
benchmarks and Lab appear under their own names in Power and cost. Without it everything still works while the console
and the server run on the same machine.

## Using the console, screen by screen

**Top bar** (every screen): the server's state ("✓ Serving", "! Restart pending", "Restarting…", "× Stopped"), the
model and cards, the active preset, power now and cost today (click: Power and cost), settings search (`/` or `⌘K`),
and alerts with their count. The side menu groups the screens by task; under it a card names this machine (cards,
VRAM, RAM, engine version). Below about 800 px wide the menu moves above the content, so it works on a phone.

**Configure** (Set up): a model's settings.
- Pick the model at the top (**All N models** lists every checkpoint found in the models folder; a model the engine
  cannot serve is shown with the reason, and Configure says that reason instead of planning it).
- The settings come as one card per category (Model and network, Capacity and memory, Speculative decoding, ...), each
  with how many of its settings are changed or have a problem. The cards open folded, a heading per category: click
  one to unfold it (**Unfold all** / **Fold all** beside the search). **Find a setting** filters every card and shows
  the matching ones unfolded; a link to a setting (from a problem, a plan or search) unfolds its card. Settings the
  model does not read are folded away: **Show** at the foot of a card lists its own, and categories the model reads
  nothing of are one line at the end. Choosing another model keeps the page where it was.
- Choosing a setting opens it full width right under its card: what it gives, what it takes, whether it changes the
  output ("changes output") and its memory, with the plan of each of its values. Search with `/`; the up and down
  arrows move through the settings.
- The memory plan (per card: weights, KV pool, free VRAM after) is recomputed for every change, before anything is
  launched. "✓ No problems. Ready to launch." or the problem and the setting to change (**Go to setting**). Values
  the server refuses before it plans (a value it does not take, a drafter of another model) show as "Will not load"
  with the server's reason, and **Go to setting** opens the setting the reason names (a drafter of another model
  names the drafter setting).
- The bar at the bottom of the page stays in view while the settings scroll: whether the draft loads, the tightest
  card's VRAM, the KV pool, how many full contexts it holds at once, the experts in VRAM (MoE models), the free VRAM
  and the pinned host RAM, each with how far an unsaved edit moved it from the saved settings (`+60%`, `−2,066`).
  **Plan details** scrolls up to the whole plan. Save, Save as preset and Launch sit under it.
- **Experts: VRAM and host RAM** (MoE models, inside the memory plan): how many routed experts there are, how many
  the plan keeps in VRAM (hot) and in pinned host RAM (cold, read over PCIe when a step needs one), what one expert
  takes on each side, how many more the host RAM could take, and what KV lending lends back into the pool's free
  pages. Its calculator prices moving experts (VRAM freed per card, the KV tokens that VRAM would hold, host RAM
  pinned) and sets **Hot experts in VRAM** to the count; **Auto** asks for as many as fit again. The value table of
  a setting that moves memory adds an "Experts in VRAM" column on these models.
- **Save** writes the model's settings file (`models/<id>.env`); **Launch** (or **Save and launch** / **Restart**)
  starts the server with them. The settings file keeps its earlier versions (the last 20).
- Saving never restarts a running server: the top bar then says "Restart pending" until you restart it.

**Presets** (Set up): named sets of settings for a model.
- Built-in presets are the project's shipped settings (read-only, can be hidden). A settings file named after the
  checkpoint's folder gets the shipped presets whose `XEN_MODEL` names the same folder (Qwen4-35B-A3B:
  `models/presets/qwen4-35b-a3b*.env`). You can save the current settings
  as a preset, import a preset file or a benchmark's `results.json` (drop a `.json`), and export a preset to share it.
- Opening a preset shows what it would change against the current settings, which changes alter output, and whether
  the plan says it loads. **Apply** writes the ticked changes to the settings; **Undo** takes them back until the
  next launch. It never restarts on its own: **Restart now** when you want it running.

**Keys** (Set up): see [Keys](#keys-sign-in-api-keys-admin-token).

**Serve** (Run): the running server.
- **Launch** when stopped (the model the top bar shows, with its saved settings); while loading, a bar of the weights
  read so far with the time left, and **Cancel**; while serving, **Restart** and **Stop**. A restart lets running
  replies finish first. A server that has not ended 5 seconds after **Stop** gets **Kill now**. While a benchmark or
  a Lab experiment holds the server, Restart and Stop wait for it: cancel the run first.
- Live numbers, refreshed twice a second (every tick of the server), gliding to each new value: speed for all streams
  and per stream, decode step time against its floor, tokens per step, the KV pool, each stream's state, and where
  the step loop's time goes. **All streams** is the tokens of every stream per second over the last 5 seconds (prompt
  reading included, as the launcher's terminal view counts it over about 6 seconds); "now" under it is the last half
  second, which runs higher between prompt reads. The last 15 minutes are kept.
- When the server stops on an error, the error and its log line are shown, with **Open logs**.

**Power and cost** (Run): what the cards (and the host) draw and what it costs.
- Enter your electricity price per kWh first (and, if you want an alert, a daily budget); the tariff dialog has the
  currency and an optional off-peak price. The console reads each card's energy counter every second; the host's
  power is measured where Linux lets this user read it (RAPL), else estimated and marked "~".
- Today's energy split into prefill, decode, cache restore and idle, cost per million tokens, cost by client (by API
  key name, else by address), the last hour, and a calendar of past days. Over the daily budget, an alert says so.
- Nothing is sent anywhere: the energy log stays in `models/console/energy/`.

**Logs** (Run): the server's log, a line for each request the server takes and ends (its prompt, cached and generated
tokens, first-token time, speed and client), the console's own lines and the benchmarks', with filters (by level, by
source) and search.

**Benchmarks** (Measure): measure the running model, in three tabs.
- **Results**: the runs, kept with the settings they ran with: **Compare runs**, the HTML **Report**, export and
  import. Each run shows three speeds. **1 stream, decode**: one request alone, its tokens per second after the first
  token. **N streams, decode**: the server's tokens per second of its decode steps at the most streams, prompt reading
  left out (the speed the server decodes at). **N streams, end to end**: every token over the wall time, so it also
  pays for reading each request's prompt; with the quick preset's 2,048-token prompts and 256-token replies prompt
  reading takes a large share of the time, so this is well below decode. Runs made before the console recorded the
  server's decode speed show a dash there. A run also records **tokens per step** (the server's own count over the
  decode step), **accepted drafts per step** (drafts accepted per speculative step, from the server's totals: at one
  stream it is tokens per step less the model's own token), the first-token p95,
  and **energy per 1M output tokens**: the cards' energy for one stream's requests (the bench meters the cards, not
  the host) over the tokens generated, at the tariff's price per kWh when the run ended; a dash when the cards'
  energy counter cannot be read.
- **Run** runs a benchmark preset (**Quick** or **Full**, or your own) with the current settings or a settings
  preset; the estimate in minutes is shown before it starts. While it runs, the server is reserved: launch, stop and
  other runs wait. A run with a settings preset relaunches the model with it and puts the saved settings back after.
  Its progress and its result are on **Results**.
- **Presets**: the benchmark presets, the chosen one's description beside the list, **Run with it**, and (for your
  own) **Edit**, **Copy**, **Delete**; built-in presets are copied, never changed.
- **New benchmark preset** has two forms. **Simple**: streams at once, prompt and reply lengths, context depths and
  repeats (decode, the concurrency sweep, prefill and decode at depth). **Scenarios**: any of the bench's scenarios
  (the ones `xenithium-bench list` shows) in the order you choose, each with its own parameters; an empty field keeps
  the scenario's default, shown greyed in the field, with the bench's description of the parameter under it. A
  parameter that counts things (passes, depths, streams) takes whole numbers; a rate, a duration or a percentage
  may have a fraction. A value of the wrong kind is refused when the preset is saved, not when the run starts.
  **Start from** copies one of the bench's suites (its scenarios and the parameters it changes) or the simple form's
  fields; switching a simple preset to **Scenarios** gives the same steps it ran. **Short prompts** chooses what
  decode, the concurrency sweep and arrivals send: the bench's own prompts, or corpus documents of a fixed length.
  The estimate covers decode, the concurrency sweep, prefill and decode at depth; it uses the model's newest run
  here (its decode speed at each stream count, its prompt speed) and counts each prompt's reading once; it names the
  other scenarios ("and the time of needle, quality (not estimated)"). A preset whose step needs more context than
  the model has (a document longer than its context, or a depth list of which none fits) cannot run on it, and says
  which step.
  Presets made before the scenario form open and run as they did.
- The Run tab warns when the preset keeps more streams in flight than the chosen settings serve (**Streams at
  once** in the settings): the rest wait in the queue and the result measures the queue. For a preset of chosen
  scenarios the count is the most any step keeps in flight at once (the concurrency sweep's largest level, a late
  prompt beside its streams, the agents of a long-agents step); a scenario that sends one request at a time, or at a
  fixed rate, counts as one.

**Lab** (Measure): compare two values of one setting.
- **New experiment**: pick the setting and the two values. The Lab runs the model with each, sends the same prompts,
  and reports speed, tokens per step, step time and whether the output stayed identical. **Apply to settings** or
  **Save as preset** keeps the winner. Like a benchmark, it reserves the server while it runs.

**Chat** (Use): talk to the served model.
- Conversations stay in this browser only. Sampling can be set per chat. The answer's footer shows its speed, tokens
  and cost; **Show how it was generated** marks which tokens came from the model and which from the drafter.

**Console settings** (link under the side menu): where the console keeps its files, and what this browser keeps (unsaved
edits, the last 15 minutes of live numbers).

## Where things are kept

| What | Where |
|---|---|
| A model's settings | `models/<id>.env` (and `models/<id>.tp<N>.env` for a card count), the same files `scripts/launch.sh` edits |
| Shipped settings (built-in presets) | `models/presets/` (never written) |
| Your presets | `models/user-presets/<model>/<name>.json` |
| The console's settings (address, sign-in token, admin token) | `console.env` in the project folder (readable by you only; `console.env.example` is the template) |
| A token or admin token set on the Keys screen, the tariff | `models/console/console.json` (readable by you only) |
| API keys | `models/console/keys.json` (readable by you only; `keys.example.json` shows the format) |
| Energy log | `models/console/energy/<date>.jsonl` |
| Settings versions (undo) | `models/console/versions/<model>/` |
| Benchmark runs and presets | `models/console/bench/runs/<id>/results.json`, `models/console/bench/presets/` |
| Lab experiments | `models/console/lab/` |
| The console's log and pid | `build/launch/console.log` (the run before: `console.log.1`), `build/launch/console.pid` |
| The model server's log and pid | `build/launch/server.log`, `build/launch/server.pid` |

`console.env`, `models/` (except `models/presets/`) and `build/` are not tracked by git: your settings, keys and logs
stay local. Checkpoints are found in the models folder: `XEN_MODELS_DIR` in `server.env` (empty: the project's
`models/`), or `scripts/console.sh start 0.0.0.0:8800 --models DIR`.

## When something goes wrong

| What you see | What to do |
|---|---|
| Other computers cannot open it | [Opening it from another computer](#opening-it-from-another-computer): the address in `console.env`, the firewall, a host name |
| The page says the app is not in this build | `scripts/build-console.sh --no-server`, then `scripts/console.sh restart` |
| `start` says the address is in use | Another program (or another console) has the port: `scripts/console.sh status`, or another port in `XEN_CONSOLE_ADDR` |
| `start` says nobody has decided about a console token | `XEN_CONSOLE_TOKEN` in `console.env` is empty while it listens on the network: put a token there (or `XEN_CONSOLE_AUTH=off`) and start again |
| The browser shows "421" | You opened it by a host name the console does not know: add it to `XEN_CONSOLE_HOSTS` in `console.env` and restart |
| The browser asks for a token | `scripts/console.sh token` on the machine prints it |
| A model is greyed out in Configure | The engine cannot serve that folder; the reason is written under it |
| The plan says it will not load | The plan names the setting to change (fewer streams, a shorter context, a smaller KV pool); **Go to setting** opens it |
| The plan did not run | The reason says why: `build/xenithium-server` missing (`scripts/build-host.sh xenithium-server`), or it timed out (edit a value to run it again) |
| Launch fails or the server stops | Serve shows the error and its log line; **Logs** has the whole server log |
| Serve shows no live numbers (decode step, tokens per step, streams) while the model serves, or the alert "The server keeps ending its live stream" | The model server was built before the console: `scripts/build-console.sh`, then **Stop** and **Launch** the model so the new server runs |
| Power shows "no energy counter" | The card's driver exposes no energy counter to this user; power and cost stay empty for it |
| Host power is marked "~" | The host's counter is readable by root only; the tariff's host estimate is used |
| API keys say the server does not check them | The running server is an older build: rebuild (`scripts/build-console.sh`) and restart it from Serve |
| Anything else | `scripts/console.sh logs` and the **Logs** screen |
