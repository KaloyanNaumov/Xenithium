#!/usr/bin/env bash
# compose.yaml's healthcheck, run through docker/entrypoint.sh so SERVE_ENV names the settings file the server started
# from: GET /health on the address the server was given. The address comes from start-server.sh's dry run, the one
# place that reads the settings, so a port or host set only in the settings file is the one checked.
set -uo pipefail
cd "$(dirname "$0")/.."
read -ra cmd <<<"$(SERVE_DRY_RUN=1 scripts/start-server.sh 2>/dev/null)"
host=127.0.0.1 port=""
# a flag given twice: the later one wins, as in the server's own parsing
for ((i = 1; i + 1 < ${#cmd[@]}; i++)); do
  case ${cmd[i]} in
    --host) if [[ ${cmd[i+1]} == 0.0.0.0 || ${cmd[i+1]} == :: ]]; then host=127.0.0.1; else host=${cmd[i+1]}; fi ;;
    --port) port=${cmd[i+1]} ;;
  esac
done
[[ -n $port ]] || { echo "healthcheck: start-server.sh's dry run gave no --port" >&2; exit 1; }
[[ $host == *:* ]] && host="[$host]"
exec curl -sf -o /dev/null "http://$host:$port/health"
