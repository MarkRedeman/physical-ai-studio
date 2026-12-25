---
name: prepare-release
description: Prepares and publishes versioned releases of the Physical AI Studio repository. Triggered by requests to bump `physicalai-studio` or `physicalai-train`, prepare release notes or a release PR, cut `app/vX.Y.Z` or `lib/vX.Y.Z` tags, or verify GitHub Releases and PyPI publications.
license: Apache-2.0
---

# Preparing repository releases

Treat `physicalai-studio` and `physicalai-train` as separate distributions with separate versions. Their source-of-truth versions are `application/backend/pyproject.toml` and `library/pyproject.toml`, respectively. Studio runtime code reads its installed distribution metadata; workflows read the relevant project metadata. Do not introduce a shared version file or assume both packages must always have the same version.

## Workflow

1. **Check release state.** Review the [release process](../../../RELEASE.md) and find the draft release PR for each requested component. Check the generated versions and notes against `main` and the previous `app/v*` and `lib/v*` tags. Confirm the proposed versions are unused on GitHub and PyPI.
2. **Validate compatibility and packaging.** Check the `physicalai` and `physicalai-train` requirements against what the released code needs. Make dependency changes in a regular PR to `main` so release-please picks them up. Verify both lockfiles with `uv lock --check`. Build the library with `uv build --no-sources` from `library/`; validate the Studio wheel with `bash application/backend/scripts/build_package.sh` when UI dependencies are available.
3. **Release only when explicitly requested.** Merging the release PR creates the tag and GitHub Release and dispatches the publishers. Wait for required checks and code-owner reviews. If Studio requires the new library, verify the library version on PyPI before merging the Studio release PR.
4. **Verify publication.** Check the release tag and GitHub Release, the published package version on PyPI, and the Studio and trainer images in GHCR for an app release.
