# Security

B-Line is our modified fork of Niluthon's Xenithium. This page says what `scripts/install.sh` does on your machine,
what it downloads and how each download is checked, and how to tell us about a vulnerability. Every claim below can
be checked in the scripts named next to it. `scripts/install.sh --dry-run` prints every step and changes nothing.

## What `scripts/install.sh` does, step by step

It asks before every download and before every `sudo`. `--yes` answers the download questions; `sudo` steps still need
`--sudo` or a yes.

1. **Checks.** Reads `/sys` (PCI tree), `/proc/meminfo`, `/etc/os-release`, free disk. Writes nothing.
2. **Runtime.**
   - Intel's GPU driver (compute-runtime 26.44.40734.8 and IGC 2.43.9): `scripts/b70/get-neo-26.44.sh` downloads six `.deb`
     files, checks each against a sha256 in the script, and **unpacks them into a folder of yours** (`~/neo-26.44.40734.8`).
     Nothing is installed system-wide, no `sudo`.
   - Level Zero loader, only if the system has none: `git clone --branch v1.34.0` of `oneapi-src/level-zero`, built into
     your home folder (`scripts/b70/build-ze-loader.sh`, no `sudo`). This is pinned by git tag, not by checksum.
   - Build tools and oneAPI 2026.2 (Intel's compiler and oneDNN), only if missing, and only after a yes: `scripts/install-deps.sh`
     runs `apt` through `sudo`, adds Intel's oneAPI apt source and the `kobuk-team/intel-graphics` PPA (their signing keys
     are in `docker/keys/` and checked by sha256), and pins every package it installs to the tested version
     (`docker/deps.lock`, written to `/etc/apt/preferences.d/xenithium-deps.pref`).
3. **Build.** Compiles the engine from this checkout (`scripts/b70/build.sh`). No download.
4. **Model.** Downloads from Hugging Face with `hf download`, at a pinned revision, into a `.part` folder; then checks the
   file list, that there are no symlinks, and the sha256 of every file against `scripts/data/*.sha256`; only then renames
   it into place. A file that does not match stops the install.
5. **Bake** (only with `--from-source`): converts Qwen's BF16 files into our format on your machine (`scripts/b70/bake.sh`).
6. **Serve.** Starts the server as your user (never root), on `127.0.0.1`, with a random API key.
7. **Router and smoke test.** With 3 or more cards, a small local router. Then one request to your own server.

Optional and after a yes: raising the cards' minimum clock and the PCIe power policy (needs `sudo`; the old values are saved,
and `--uninstall` puts them back).

## Every URL the installer downloads from

| What | From | Pinned by | Checked by |
|---|---|---|---|
| Pre-baked 4-bit model (about 45 GB) | `huggingface.co/nxtlvltech/Qwen4-35B-A3B-B-Line-int4` | commit `d22d73d8e36bb86eaa60c696c576925df694e557` | sha256 of every file: `scripts/data/qwen4-35b-a3b-bline-int4.sha256` |
| Pre-baked 8-bit model (`--bits 8`, about 60 GB) | `huggingface.co/nxtlvltech/Qwen4-35B-A3B-B-Line-int8` | commit `2cbb88a9619d1c8455d9f6b290d703a784acd087` | `scripts/data/qwen4-35b-a3b-bline-int8.sha256` |
| Qwen4 originals (only `--from-source`, about 106 GB) | `huggingface.co/Qwen/Qwen4-35B-A3B` | commit `849378c8db0d4537b7c6731738147378729d8920` | `scripts/data/qwen4-35b-a3b.sha256` |
| DFlash2 drafter (0.8 GB; belongs to RadixArk, Apache-2.0) | `huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2` | commit `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7` | `scripts/data/qwen4-35b-a3b-dflash2.sha256` |
| GPU driver `.deb` files | `github.com/intel/compute-runtime/releases/download/26.44.40734.8`, `github.com/intel/intel-graphics-compiler/releases/download/v2.43.9` | release tags | sha256 of each file in `scripts/b70/get-neo-26.44.sh` |
| Level Zero loader source | `github.com/oneapi-src/level-zero`, tag `v1.34.0` | git tag | none beyond the tag |
| oneAPI packages | `apt.repos.intel.com/oneapi` | versions in `docker/deps.lock` | apt signatures, key sha256 |
| GPU user-mode packages | `ppa.launchpadcontent.net/kobuk-team/intel-graphics/ubuntu`, and `launchpad.net/~kobuk-team/+archive/ubuntu/intel-graphics/+files` for a locked build that left the index | versions and sha256 in `docker/deps.lock` | apt signatures; sha256 for the files |
| `hf` tool (only if you have none) | PyPI, via `pipx install huggingface_hub` | not pinned | pip's own checks |
| Before a model download: the file list and the first 16 MiB of the largest file, to print size and time | `huggingface.co` (or `$HF_ENDPOINT`) | the same revision | none (nothing is kept; `BLINE_HF_ESTIMATE=0` skips it) |

Model downloads use 16 parallel workers and Hugging Face's hf_xet high-performance mode (`BLINE_HF_WORKERS`,
`HF_XET_HIGH_PERFORMANCE`); a stopped download resumes. Revisions stay pinned and sha256 checks still run after.

## No telemetry

- The engine, the server, the router and the installer contain no analytics, usage reporting or update check. The only
  connections the installer makes are the ones in the table above, and the smoke test to your own server.
- The `hf` tool is Hugging Face's, not ours. Its anonymous usage ping is switched off for our downloads
  (`HF_HUB_DISABLE_TELEMETRY=1`, set by `scripts/lib-hf-download.sh` unless you set it yourself). Other uses of `hf` on your
  machine are your own settings.
- The server fetches an image or video URL only when a request names one (`XEN_MEDIA_URLS=0` turns that off). It refuses
  loopback, private, link-local, CGNAT, unique-local, multicast and cloud-metadata addresses, connects to the address it
  checked, and checks again on every redirect; `--media-domains` limits it to a list of hosts.

## Defaults that keep it local

- The server listens on `127.0.0.1` only. A bind to any other address is refused unless an API key file is set (or you
  pass `--allow-insecure-bind`). The installer writes a random key to `~/.local/share/bline/api-key` (mode 600, never
  printed).
- ffmpeg (video input) runs with a fixed input format and a protocol whitelist.
- `compose.yaml` has no docker socket, no host process table, no host network and no home-folder mount; the API is
  published on `127.0.0.1` behind a key. The older everything-shared setup is `compose.dev.yaml`, development only.
- Nothing runs as root except the `apt` and clock steps you approve.

## Fixed issues

- **rc9 (11 Dec 2026): a conversation could be continued from another conversation's saved state.** With KV spill on
  (on by default for the installer's copies; otherwise `--kv-spill-dir` or `XEN_KV_SPILL_DIR`), rc2 to rc8 could reload
  a parked conversation from the saved record next to the one chosen for it, once the spill folder held
  `--kv-spill-records` conversations (64 by default). On a server shared by several users or agents, an answer could
  then be built over another user's context, with no error. Update to rc9. Until then turn the spill off (`spill_gib=off`
  in `~/.local/share/bline/layout`, or no `--kv-spill-dir`) or add `--kv-spill-records 0`. Details: [CHANGES.md](CHANGES.md)
  (rc9) and [troubleshooting](docs/troubleshooting.md#answers-from-another-conversation-or-minutes-at-a-quarter-of-the-speed-kv-spill-on-rc8-and-older).
- The KV spill folder holds what users sent and got back (token IDs in `index.bin`, KV state in the records; files mode
  600). It stays on disk across restarts (since rc9 the server also uses it again after one); empty it while the server
  is stopped if you need it gone.

## Reporting a vulnerability

Please do not post details in a public issue. Use GitHub's private route: the **Security** tab of
`github.com/nxtlvlyt/b-line` -> **Report a vulnerability**. If that button is missing, open an issue that says only
"security contact request" (no details) and we will arrange a private channel. Say which version (`git describe` or
the commit), what you did and what happened. We aim to answer within 7 days and tell you when it is fixed.

Earlier reports that shaped this page: issue #9 (network bind, URL fetching, ffmpeg, compose).
