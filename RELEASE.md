# Release Process

Studio uses [release-please](https://github.com/googleapis/release-please) to maintain two independent releases:

| Release          | Changes tracked                          | Git tag      | Published artifacts                                                                                          |
| ---------------- | ---------------------------------------- | ------------ | ------------------------------------------------------------------------------------------------------------ |
| Studio           | `application/` (backend, UI, and Docker) | `app/vX.Y.Z` | `physicalai-studio` wheel with the UI; signed Studio (CPU, XPU, CUDA) and trainer (XPU, CUDA) images in GHCR |
| Training library | `library/`                               | `lib/vX.Y.Z` | `physicalai-train` wheel and source distribution                                                             |

## Releasing

1. Squash-merge PRs to `main` with [Conventional Commit](https://www.conventionalcommits.org/) titles. `feat` bumps minor, `fix` and `perf` bump patch, and `!` or a `BREAKING CHANGE` footer bumps major. Other configured types can appear in the changelog.
2. The **Release Please** workflow creates or updates a draft release PR for each affected component. These PRs update the changelog, manifest, `pyproject.toml`, and the version records in the `uv.lock` files. The library PR also updates Studio's lockfile because Studio uses the local library during development and container builds.
3. Mark the selected release PR ready for review, approve its Actions runs if GitHub requires approval, and merge after the required checks pass. If Studio depends on a new library release, publish and verify the library on PyPI before merging the Studio release PR. Dependency requirements are maintained on `main` as part of the changes that need them.
4. Once the release PR merges, release-please creates the tag and GitHub Release. **Release Please** dispatches the same tag to **Publish PyPI** for the library or to **Publish Application PyPI** and **Publish Application Images** for Studio. The image workflow builds and signs the redistributable images with the `X.Y.Z` image tag.

The repository's Actions settings must allow GitHub Actions to create pull requests. If a publishing workflow fails or its dispatch fails after the GitHub Release is created, rerun the failed workflow or manually run the affected publisher on the existing tag. Pushing a stable tag does not start publishing. Verify the package on PyPI and, for Studio, check the five versioned images in GHCR.

## Release candidates and TestPyPI

- Use the existing TestPyPI workflows to validate Python distributions before releasing.
- Push an `app/vX.Y.ZrcN` tag at a commit whose Studio metadata version is `X.Y.Z` to build signed candidate images. Stable images are built from the tag created by release-please after the release PR merges.
