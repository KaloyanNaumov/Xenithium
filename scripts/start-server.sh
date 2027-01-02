#!/usr/bin/env bash
# Starts xenithium-server (build it first: scripts/build-host.sh xenithium-server).
# Settings come from ./server.env when present (KEY=value lines), else the defaults; every setting is documented in
# docs/server-env.md. SERVE_ENV=FILE reads FILE instead of ./server.env (scripts/launch.sh uses it). The server itself
# layers the settings (xenithium-server --settings: the model's and the setup's files under models/, the environment,
# the settings file). Extra arguments are appended to the command line (a later flag wins). SERVE_DRY_RUN=1 prints the
# equivalent command instead of running it; SERVE_PLAN=1 (or idle) prints the load's memory plan.
set -euo pipefail
cd "$(dirname "$0")/.."
env_file=${SERVE_ENV:-server.env}
if [[ -n "${SERVE_ENV:-}" && ! -f "$env_file" ]]; then
  echo "start-server: SERVE_ENV=$env_file not found" >&2
  exit 1
fi
[[ -f "$env_file" ]] || env_file=""
[[ -x build/xenithium-server ]] || { echo "start-server: build/xenithium-server missing; run scripts/build-host.sh xenithium-server" >&2; exit 1; }
# the server resolves the settings, also for a dry run, so it needs its libraries (oneAPI's runtime, oneDNN) from any
# caller (the container's health check, a plain shell); set up every time, so a caller with another oneAPI in its
# environment still runs the server on the one it is built and tested with (~0.2 s). Skipped when the caller's environment
# already holds that very compiler (XEN_ONEAPI with its lib on LD_LIBRARY_PATH), as a runtime bundle's env.sh does: a
# bundle has the libraries only, no oneapi-vars.sh to source.
[[ -n "${XEN_ONEAPI:-}" && ":${LD_LIBRARY_PATH:-}:" == *":$XEN_ONEAPI/lib:"* ]] || source scripts/oneapi-env.sh
server=(./build/xenithium-server --settings "$env_file")
if [[ "${SERVE_DRY_RUN:-0}" == 1 ]]; then exec "${server[@]}" --print-command "$@"; fi
# SERVE_PLAN=1: the load's memory plan as JSON (VRAM per card, pinned host RAM, KV tokens, hot experts, what will not
# work) on the cards' free VRAM now; SERVE_PLAN=idle: on idle cards. No model load, so it runs beside a live server (the
# launcher's plan); exit 2 when it does not fit (the plan still printed)
if [[ "${SERVE_PLAN:-0}" == 1 ]]; then exec "${server[@]}" "$@" --plan; fi
if [[ "${SERVE_PLAN:-0}" == idle ]]; then exec "${server[@]}" "$@" --plan idle; fi
# the start's own checks read the resolved command: port, cards, stub
read -ra cmd <<<"$("${server[@]}" --print-command "$@" 2>/dev/null)"
flag() { local i v=""; for ((i = 1; i + 1 < ${#cmd[@]}; i++)); do [[ ${cmd[i]} == "$1" ]] && v=${cmd[i+1]}; done; printf '%s' "$v"; }
port=$(flag --port) tp=$(flag --tp) card=$(flag --card)
stub=0
for w in "${cmd[@]}"; do [[ $w == --stub ]] && stub=1; done
# The card numbers a setup takes: XEN_CARD's specced list, or TP consecutive cards from one starting card
# (unset spec: the block from 0, the first cards). card_set TP SPEC prints the numbers space-separated.
card_set() {
  local tp=$1 spec=${2:-0} i out=""
  [[ $tp =~ ^[0-9]+$ && $tp -ge 1 ]] || tp=2
  [[ $spec == *,* ]] && { echo "${spec//,/ }"; return; }
  [[ $spec =~ ^[0-9]+$ ]] || spec=0
  for ((i = 0; i < tp; i++)); do out+="${out:+ }$((spec + i))"; done
  echo "$out"
}
arg_flag() { local prev= w v=; for w in $1; do [[ $prev == "$2" ]] && v=$w; prev=$w; done; printf '%s' "$v"; }
# a running server holds its cards: the start goes through only when the two setups share no card (one model per card).
# A server whose command line names no --tp (started through a settings file) has cards this script cannot know: it is
# taken to hold all of them, as the old both-cards rule did.
this_set=$(card_set "${tp:-2}" "$card")
while read -r pid args; do
  [[ -z "$pid" ]] && continue
  other_tp=$(arg_flag "$args" --tp)
  if [[ -z "$other_tp" ]]; then
    echo "start-server: a xenithium-server is already running (pid $pid), its cards are not on the command line (a settings-file start); stop it first" >&2
    exit 1
  fi
  other_set=$(card_set "$other_tp" "$(arg_flag "$args" --card)")
  overlap=""
  for c in $this_set; do [[ " $other_set " == *" $c "* ]] && overlap="$overlap $c"; done
  [[ -z "$overlap" ]] && continue
  echo "start-server: a xenithium-server is already running (pid $pid, cards$other_set); it shares cards$overlap with this setup" >&2
  exit 1
done < <(pgrep -a -x xenithium-serve || true)
source scripts/containers.sh
if (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null; then
  holder=$(containers_publishing "$port")
  echo "start-server: port $port is in use${holder:+ by container $holder}; set another with XEN_PORT or --port N" >&2
  exit 1
fi
# other containers hold the cards (a server in one of this project's was caught by the check above). Unseen, the
# server starts as on a host without Docker: the compose `server` service never gets the host's Docker socket.
if [[ "$stub" != 1 ]]; then
  if ! others=$(foreign_containers); then
    echo "start-server: $others; not checking whether one holds the cards" >&2
  elif [[ -n "$others" ]]; then
    echo "start-server: containers hold the cards ($others); stop them first" >&2
    exit 1
  fi
fi
exec "${server[@]}" "$@"
