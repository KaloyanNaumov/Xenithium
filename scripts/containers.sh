# Sourced by the scripts that need the cards (start-server.sh, make-hot-rank.sh, bench.sh, test.sh, bake-mtp*.sh):
# which other containers are running, and whether that could be seen at all.
#
#   source scripts/containers.sh
#   if others=$(foreign_containers); then [[ -n $others ]] && ...held...; else ...$others is why it cannot see...; fi
#
# This project's own containers (label org.xenithium=1, docker/Dockerfile) are not counted: they share the host's
# process table (compose.yaml, pid: host), so a server in one is seen by the callers' own process checks, and the
# container a script runs in is one of them.
#
# Returns 0 with the names (space-separated, empty when none) when Docker answered or is not installed (no Docker, no
# containers), 1 with the reason when the docker CLI exists but cannot ask the daemon: this project's containers get
# the host's socket only on request (compose.docker-socket.yaml), and a native user may lack the docker group. The
# caller decides what a blind check means for it; it is never read as "no containers".
foreign_containers() {
  command -v docker >/dev/null 2>&1 || return 0
  local out
  if ! out=$(docker ps --format '{{.Label "org.xenithium"}}'$'\t''{{.Names}}' 2>&1); then
    local why=${out%%$'\n'*}
    if [[ -f /.dockerenv ]]; then
      why+="; this container has no Docker socket (opt in: XEN_DOCKER_SOCKET=1 scripts/docker.sh, compose.docker-socket.yaml), or run it on the host"
    else
      why+="; start Docker or join the docker group, or run it where \`docker ps\` works"
    fi
    printf 'cannot see other containers (docker ps: %s)' "$why"
    return 1
  fi
  # rows without a tab are the CLI's own notices (stderr shares $out), not containers
  awk -F'\t' 'NF >= 2 && $1 != "1" {print $2}' <<<"$out" | tr '\n' ' ' | sed 's/ *$//'
}
