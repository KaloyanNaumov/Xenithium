# Versions and releases

## Version numbers

Releases are numbered `X.Y.Z` (semantic versioning) and tagged `vX.Y.Z` in git. While `X` is 0:

- `Y` moves for a new model family or feature, and for any change you must act on: a setting renamed or removed, a
  change to the HTTP API, to the presets' format or to a baked checkpoint's format.
- `Z` moves for fixes and speed-ups that change nothing you rely on.

The git tag is the only place a version is written. A build reads it with `git describe`, and the server reports it
in `GET /version` and as `build` in `GET /v1/models`:

| Build | Reports |
| :--- | :--- |
| a release | `v0.2.0` |
| five commits past a release | `v0.2.0-5-gabc1234` (`abc1234`: the commit) |
| with uncommitted changes | `...-dirty` |
| a Docker build without `XEN_BUILD_REV` (`scripts/docker.sh build` sets it) | `unknown` |

## Released images

Each release publishes an image on GitHub's container registry:

| Tag | Follows |
| :--- | :--- |
| `ghcr.io/niluthon/xenithium:0.2.0` | that release only |
| `ghcr.io/niluthon/xenithium:0.2` | the newest `0.2.x` (its fixes) |
| `ghcr.io/niluthon/xenithium:latest` | the newest release |

`compose.yaml` runs the image `xenithium:beta`. To run a released one, tag it so:

```bash
docker pull ghcr.io/niluthon/xenithium:0.2
docker tag ghcr.io/niluthon/xenithium:0.2 xenithium:beta
docker compose up -d server
```

The release notes (GitHub, Releases) list the commits since the previous release and the merged pull requests.

## Making a release (maintainers)

1. Run the GPU gates on the release commit (`scripts/test.sh` with the cards free). GitHub's machines have no Arc
   cards, so only the host gates run there.
2. Merge it to `master` and push.
3. Run the release script on `master`:

   ```bash
   scripts/release.sh minor --dry-run   # the checks and the notes, nothing else
   scripts/release.sh minor             # patch | minor | major | X.Y.Z
   ```

   It refuses unless the checkout is on `master`, has nothing uncommitted and matches `origin/master`, and the new
   version comes after the previous release. Then it builds the tree from scratch in `build/release-check/` (no
   warnings, the host gates pass; `--skip-build` skips it), shows the notes, asks, tags the commit `vX.Y.Z` and pushes
   the tag.
4. The tag starts `.github/workflows/release.yml`: it checks the tag (`vX.Y.Z`, annotated, on `master` or a
   `release/*` branch), builds the image (the build stage compiles the engine and runs the host gates), pushes it to
   ghcr.io and publishes the GitHub Release. Follow it under the repository's Actions tab.

A fix to an older version goes on a branch from its tag and is released from there:

```bash
git switch -c release/0.2 v0.2.0
# commit the fix, git push -u origin release/0.2
scripts/release.sh patch --branch release/0.2    # v0.2.1; :latest stays on the newer release
```

If the workflow fails, nothing is published but the tag. A failure outside the code (the registry, the network):
re-run the job from the Actions tab. A failure in the code: delete the tag
(`git push origin :refs/tags/vX.Y.Z && git tag -d vX.Y.Z`), fix, and release again.

The first image a repository pushes to ghcr.io is private: once, in the package's settings on GitHub (Packages,
`xenithium`, Package settings), set its visibility to public.
