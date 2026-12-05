#!/usr/bin/env bash
# Releases a new version: checks the checkout, builds it from scratch (no warnings, the host gates pass), shows the
# notes, then tags the release commit vX.Y.Z (annotated) and pushes the tag. The tag starts
# .github/workflows/release.yml, which builds the image, pushes it to ghcr.io and publishes the GitHub Release.
#
#   scripts/release.sh patch | minor | major | X.Y.Z  [--dry-run] [--skip-build] [--yes] [--branch BRANCH]
#
#   patch / minor / major   the next version after the previous release (0.2.0 -> 0.2.1 / 0.3.0 / 1.0.0)
#   X.Y.Z                   that version (the first release has no previous one to count from: name it)
#   --dry-run               every check and the notes, no build, no tag, no push
#   --skip-build            no build from scratch (the image build on GitHub still runs the host gates)
#   --yes                   no question before tagging
#   --branch BRANCH         release from BRANCH instead of master (a fix to an older version: release/0.2)
#
# Versions are semantic, X.Y.Z: while X is 0, Y moves for a new model family or feature and for any change a user must
# act on (a setting renamed or removed, the HTTP API, the presets' or a baked checkpoint's format), Z for fixes and
# speed-ups that change nothing a user relies on. The GPU gates need the cards and are not run here: run them first.
set -euo pipefail
cd "$(dirname "$0")/.."

readonly kRemote=origin
readonly kTagPattern='v[0-9]*'
readonly kVersionRegex='^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$'

die() { echo "release: $*" >&2; exit 1; }

usage() { sed -n '6,13p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }

# The version after $1 (X.Y.Z) for a bump of kind $2.
bumped() {
  local major minor patch
  IFS=. read -r major minor patch <<< "$1"
  case $2 in
    major) echo "$((major + 1)).0.0" ;;
    minor) echo "$major.$((minor + 1)).0" ;;
    patch) echo "$major.$minor.$((patch + 1))" ;;
  esac
}

# True when version $1 sorts after $2.
version_after() { [[ $1 != "$2" && $(printf '%s\n%s\n' "$1" "$2" | sort -V | tail -1) == "$1" ]]; }

# Builds the checkout in a fresh tree under build/release-check/ with the release configuration; refuses on a build
# warning or a failing host gate. The tree is removed when it passes and kept (with its log) when it does not.
check_build() {
  local dir log warnings
  dir=build/release-check/v$1-$(date +%Y%m%d-%H%M%S)
  log=$dir/build.log
  mkdir -p "$dir"
  if ! command -v icpx >/dev/null; then
    # shellcheck disable=SC1091
    source scripts/oneapi-env.sh
  fi
  echo "release: building from scratch in $dir (log: $log)"
  if ! { cmake -S . -B "$dir" -DCMAKE_CXX_COMPILER=icpx -DCMAKE_BUILD_TYPE=Release &&
         cmake --build "$dir" -j "$(nproc)"; } > "$log" 2>&1; then
    die "the build failed: see $log"
  fi
  warnings=$(grep -c 'warning:' "$log" || true)
  ((warnings == 0)) || die "the build prints $warnings warning(s): grep 'warning:' $log; a release builds clean"
  ctest --test-dir "$dir" -L host --output-on-failure >> "$log" 2>&1 || die "a host gate failed: see $log"
  echo "release: the build is clean and the host gates pass"
  rm -rf -- "$dir"
}

bump='' branch=master dry_run=0 skip_build=0 yes=0
while (($#)); do
  case $1 in
    --dry-run) dry_run=1 ;;
    --skip-build) skip_build=1 ;;
    --yes) yes=1 ;;
    --branch) (($# >= 2)) || die "--branch needs a branch name"; branch=$2; shift ;;
    -h|--help) usage 0 ;;
    -*) die "unknown option $1 (scripts/release.sh --help)" ;;
    *) [[ -z $bump ]] || die "one version or bump only: got '$bump' and '$1'"; bump=$1 ;;
  esac
  shift
done
[[ -n $bump ]] || usage 1

# The checkout: on the release branch, nothing uncommitted, the same commit as the remote's branch, so the tag names
# exactly what GitHub builds.
current=$(git symbolic-ref --quiet --short HEAD || echo "(detached)")
[[ $current == "$branch" ]] || die "on branch $current: releases are made from $branch (git switch $branch, or --branch $current)"
[[ -z $(git status --porcelain --untracked-files=no) ]] || die "uncommitted changes: commit or stash them first (git status)"
git fetch --quiet --tags "$kRemote" "$branch" || die "cannot fetch $branch from $kRemote"
local_head=$(git rev-parse HEAD)
remote_head=$(git rev-parse "$kRemote/$branch")
[[ $local_head == "$remote_head" ]] || die "$branch is at ${local_head:0:7}, $kRemote/$branch at ${remote_head:0:7}: push or pull first"

previous=$(git describe --abbrev=0 --match "$kTagPattern" HEAD 2>/dev/null || true)
case $bump in
  major|minor|patch)
    [[ -n $previous ]] || die "no release yet to count a $bump from: name the first version (scripts/release.sh 0.2.0)"
    version=$(bumped "${previous#v}" "$bump") ;;
  *)
    version=${bump#v}
    [[ $version =~ $kVersionRegex ]] || die "'$bump' is not a version X.Y.Z (or patch, minor, major)" ;;
esac
tag=v$version
if [[ -n $previous ]]; then
  version_after "$version" "${previous#v}" || die "$tag is not after the previous release $previous"
  (($(git rev-list --count "$previous..HEAD") > 0)) || die "no commits since $previous: nothing to release"
fi
git rev-parse -q --verify "refs/tags/$tag" >/dev/null && die "tag $tag already exists here"
[[ -z $(git ls-remote --tags "$kRemote" "refs/tags/$tag") ]] || die "tag $tag already exists on $kRemote"

echo "release: $tag from $branch at $(git log -1 --format='%h %s')"
echo "release: previous release ${previous:-none}"
echo
scripts/release-notes.sh HEAD
echo

if ((dry_run)); then
  echo "release: dry run: would $( ((skip_build)) || echo 'build from scratch, ')tag $tag and push it to $kRemote"
  exit 0
fi
((skip_build)) || check_build "$version"
if ((!yes)); then
  read -r -p "release: tag $tag and push it to $kRemote? [y/N] " answer < /dev/tty
  [[ $answer == [yY] ]] || die "nothing tagged"
fi
git tag --annotate "$tag" --message "Xenithium $tag"
git push "$kRemote" "refs/tags/$tag"
slug=$(git remote get-url "$kRemote" | sed -E 's#^.*[:/]([^/]+/[^/]+)$#\1#; s#\.git$##')
echo "release: pushed $tag; GitHub builds the image and publishes the release: https://github.com/$slug/actions"
