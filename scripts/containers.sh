# Sourced by the scripts that need the cards (start-server.sh, make-hot-rank.sh, bench.sh, test.sh, bake-mtp*.sh), and
# run by the launcher (tools/launch/proc.cpp): which other containers can reach a GPU, and whether that could be seen.
#
#   source scripts/containers.sh
#   if others=$(foreign_containers); then [[ -n $others ]] && ...held...; else ...$others is why it cannot see...; fi
#
# This project's own containers (label org.xenithium=1, docker/Dockerfile) are not counted: they share the host's
# process table (compose.yaml, pid: host), so a server in one is seen by the callers' own process checks, and the
# container a script runs in is one of them. A container that was given no way to a GPU is not counted either.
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
  local name held=""
  # rows without a tab are the CLI's own notices (stderr shares $out), not containers
  while IFS= read -r name; do
    if [[ -n $name ]] && container_reaches_gpu "$name"; then held+="${held:+ }$name"; fi
  done <<<"$(awk -F'\t' 'NF >= 2 && $1 != "1" {print $2}' <<<"$out")"
  printf '%s' "$held"
}

# containers_publishing PORT: the names of the running containers that publish the host's PORT, space-separated; empty
# when none or Docker cannot say. A container on the host's network publishes nothing, so it is not named.
containers_publishing() {
  local names
  names=$(docker ps --filter "publish=$1" --format '{{.Names}}' 2>/dev/null) || return 0
  printf '%s' "${names//$'\n'/ }"
}

# container_reaches_gpu NAME: whether the container was started with a way to a GPU: privileged, a device or mount of
# /dev/dri or all of /dev, a device cgroup rule that covers DRM (char major 226), or a device request (CDI, --gpus).
# A container that cannot be inspected counts as reaching one.
container_reaches_gpu() {
  local format access line
  format='privileged {{.HostConfig.Privileged}}'
  format+='{{range .HostConfig.Devices}}{{"\n"}}path {{.PathOnHost}}{{end}}'
  format+='{{range .Mounts}}{{"\n"}}path {{.Source}}{{end}}'
  format+='{{range .HostConfig.DeviceCgroupRules}}{{"\n"}}rule {{.}}{{end}}'
  format+='{{range .HostConfig.DeviceRequests}}{{"\n"}}request{{end}}'
  access=$(docker inspect --type container --format "$format" "$1" 2>/dev/null) || return 0
  while IFS= read -r line; do
    case $line in
      "privileged true" | request) return 0 ;;
      "path /dev" | "path /dev/" | "path /dev/dri" | "path /dev/dri/"*) return 0 ;;
      "rule a"* | "rule c 226:"* | "rule c *:"*) return 0 ;;
    esac
  done <<<"$access"
  return 1
}
