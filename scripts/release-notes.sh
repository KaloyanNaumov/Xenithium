#!/usr/bin/env bash
# The notes of a release: the subjects of the commits since the previous release (the nearest vX.Y.Z tag reachable
# from it), newest first, merges left out. scripts/release.sh previews them before tagging; .github/workflows/release.yml
# publishes them on the GitHub Release.
#   scripts/release-notes.sh v0.3.0    a release's notes
#   scripts/release-notes.sh HEAD      what the next release would list
set -euo pipefail
cd "$(dirname "$0")/.."
target=${1:?usage: scripts/release-notes.sh TAG|HEAD}
git rev-parse -q --verify "$target^{commit}" >/dev/null || {
  echo "release-notes: '$target' names no commit (a tag like v0.3.0, or HEAD)" >&2
  exit 1
}
# The parent's nearest release: a tag on the target itself is the release these notes are for, not the previous one.
previous=$(git describe --abbrev=0 --match 'v[0-9]*' "$target^" 2>/dev/null || true)
if [[ -z $previous ]]; then
  echo "The first versioned release. Its history is the git log up to here."
  exit 0
fi
echo "Changes since $previous:"
echo
git log --no-merges --format='- %s (%h)' "$previous..$target"
