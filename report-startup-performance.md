# Studio server startup performance

Median warm startup fell from **4.417 s** at the branch baseline (`6dc60c0ac`) to **1.068 s** at `04414dcfd` in the original commit series (**75.8% lower**). In a separate follow-up batch, the three additional Studio changes brought startup from **1.264 s to 1.124 s** (**11.0% lower**). These comparisons use their own baselines; the timings from the two batches should not be subtracted directly.

## Commit-by-commit results

Times are in seconds. The change is the commit median minus its parent’s median; negative values mean faster startup. The range shows the fastest and slowest measured launches for the commit. The baseline range was **4.325–4.553 s**.

| Parent      | Commit      | Change in this commit                                     | Before | After |          Change | After range |
| ----------- | ----------- | --------------------------------------------------------- | -----: | ----: | --------------: | ----------: |
| `6dc60c0ac` | `65b31f68f` | Defer ML dependencies until first use                     |  4.417 | 1.266 | −3.151 (−71.3%) | 1.213–1.294 |
| `65b31f68f` | `2442b440a` | Serve Studio capability metadata without model imports    |  1.266 | 1.273 |  +0.007 (+0.5%) | 1.186–1.319 |
| `2442b440a` | `e72056c95` | Render project covers without loading Torch               |  1.273 | 1.270 |  −0.003 (−0.2%) | 1.246–1.299 |
| `e72056c95` | `38f0ca76a` | Probe video presets without importing LeRobot             |  1.270 | 1.276 |  +0.006 (+0.5%) | 1.231–1.315 |
| `38f0ca76a` | `8bb56347d` | Keep policy discovery independent of Torch                |  1.276 | 1.278 |  +0.002 (+0.2%) | 1.241–1.303 |
| `8bb56347d` | `849901b8d` | Exercise lazy imports through Studio lifespan (test only) |  1.278 | 1.263 |  −0.015 (−1.2%) | 1.211–1.295 |
| `849901b8d` | `731d598c1` | Update AsyncSSH to remove DSA startup warnings            |  1.263 | 1.273 |  +0.010 (+0.8%) | 1.221–1.286 |
| `731d598c1` | `04414dcfd` | Defer runtime plugins and export implementation imports   |  1.273 | 1.068 | −0.205 (−16.1%) | 1.001–1.087 |

Every launch of `65b31f68f` and `04414dcfd` was faster than every measured launch of its parent. The AsyncSSH update removed all five DSA deprecation warnings from each launch without a clear timing change.

## Follow-up changes

Each row adds one change to the previous configuration. The batch used the same warm CUDA serve command, isolation, and health check as the original run, with ten measured launches per configuration after a discarded warm-up. No remote trainers were configured.

| Configuration                                  |  Median |         Range | Change from previous row | Faster rounds |
| ---------------------------------------------- | ------: | ------------: | -----------------------: | ------------: |
| `04414dcfd` baseline, rerun                    | 1.264 s | 1.237–1.308 s |                        — |             — |
| Load AsyncSSH when first needed                | 1.144 s | 1.114–1.174 s |                  −120 ms |         10/10 |
| Load the `hf` CLI command on demand            | 1.142 s | 1.113–1.184 s |                    −2 ms |          7/10 |
| Scan serial ports once at startup              | 1.124 s | 1.082–1.262 s |                   −17 ms |          6/10 |
| Use the lighter plugin SDK as a local override | 1.117 s | 1.089–1.173 s |                    −7 ms |          5/10 |

Deferring AsyncSSH produced the clear startup gain; its first import now takes about **115 ms** when needed. Resolving `hf` for the first time took about **14 ms** after loading the app. The other startup differences were within run-to-run variation. The SDK change is in the Runtime checkout; Studio still uses its existing SDK pin, so **1.124 s** is the result for Studio without the override.

The up-to-date database check took **6–7 ms** once imports were loaded. Migration validation stays on the startup path. OpenAPI was identical across the baseline, the Studio changes, and the SDK override. The focused Studio suite passed **499 tests** (3 integration tests deselected); the SDK suite passed **126 tests**, with another **11 Studio tests** passing against the local SDK override.

## Further opportunities

These experiments started from the three Studio follow-up changes, with the locked SDK. The prototypes ran in temporary checkouts and are not part of the working changes.

| Candidate                                                          | Evidence                                                                                                                                           | Next step                                                                                                                                                                                                                                                       |
| ------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Defer the Hub client in the policy access API                      | **1.107 → 1.045 s** median (−62 ms; faster in 8 of 9 rounds). OpenAPI was identical. Importing the client later took about **52 ms**.              | Import `HfApi` only for policies with Hub requirements and a token. Policies with no requirements and tokenless requests can avoid it entirely. This is separate from the `hf` CLI change.                                                                      |
| Precompile bytecode when building images or preparing environments | **3.259 s** with an empty bytecode cache versus **1.091 s** with a warm cache, medians of six runs each. The OS file cache was warm in both cases. | A/B test `uv sync --locked --extra cuda --compile-bytecode` on a newly prepared environment or image. The cache experiment forced regeneration for all imports, so it does not predict how much this option will save.                                          |
| Defer building runtime-session validators                          | **1.107 → 1.093 s** median, but faster in only 4 of 9 rounds. OpenAPI was identical and eight WebSocket tests passed.                              | Low priority. If revisited, target WebSocket-only commands and events and measure first-session latency as well as startup.                                                                                                                                     |
| Fast path for up-to-date packaged databases                        | Importing the migration module after the app had already loaded cost about **54 ms**; the actual up-to-date database check cost **6–7 ms**.        | Consider only if more warm-start savings are needed. Use a build-verified migration head for the packaged configuration; fall back to Alembic for custom paths, unknown revisions, and databases that need upgrades. Keep validation before accepting requests. |

The Hub import and validator prototypes were tested independently against the same baseline in a rotating nine-round batch. The empty-cache runs used a fresh `PYTHONPYCACHEPREFIX` for each process; they did not measure dependency installation, a cold OS cache, or the historical 33.9 s startup.

## Method

- **Scope:** The eight commits on `mark/perf/optimize-server-startup` above its configured upstream, `oep/main`. The first commit’s parent, `6dc60c0ac`, is the baseline. Each row compares a commit with its immediate parent.
- **Command:** From `application/backend`, run `uv run --extra cuda physicalai-studio serve --host 127.0.0.1 --port 0`. Time from launching `uv` to its output reporting `Uvicorn running on …`, after the application lifespan startup and TCP bind. Verify that `/api/health` returns HTTP 200 on the assigned port after recording the time.
- **Environment:** Linux 6.8.0-155-generic, Intel Core i9-12900K, Python 3.13.1, uv 0.13.9, and Torch 2.15.0+cu132. Each revision ran in a detached checkout and a CUDA environment prepared with `uv sync --locked --extra cuda`. The lockfile change upgrades AsyncSSH from 2.24.2 to 2.25.0 in `731d598c1`; `cryptography` stays at 51.0.1.
- **Isolation:** Each launch used its own temporary storage and a copy of the same empty, already-migrated SQLite database. The host-global stale shared-memory sweep was skipped in every checkout to protect the running Studio server. The remaining startup path, including hardware discovery and scheduler initialization, ran normally.
- **Sampling for the original commit series:** One discarded warm-up and nine measured launches per revision (81 samples), with a fresh server process each time. Runs were sequential in rotating order, so each revision occupied each position once. OS and Python bytecode caches were allowed to warm between launches. Timing includes the normal `uv` environment check; environment creation, downloads, and database migration were outside the sample.

This measures when the API starts listening. It does not include opening the UI, feature-specific first requests (such as policy discovery or project cover generation), or startup against a populated database.

## Individual measurements

Elapsed seconds, in benchmark round order:

| Revision    |     1 |     2 |     3 |     4 |     5 |     6 |     7 |     8 |     9 |
| ----------- | ----: | ----: | ----: | ----: | ----: | ----: | ----: | ----: | ----: |
| `6dc60c0ac` | 4.486 | 4.401 | 4.417 | 4.462 | 4.468 | 4.384 | 4.360 | 4.325 | 4.553 |
| `65b31f68f` | 1.288 | 1.271 | 1.294 | 1.284 | 1.213 | 1.266 | 1.256 | 1.265 | 1.257 |
| `2442b440a` | 1.313 | 1.305 | 1.296 | 1.273 | 1.319 | 1.258 | 1.254 | 1.186 | 1.242 |
| `e72056c95` | 1.266 | 1.255 | 1.246 | 1.272 | 1.270 | 1.268 | 1.299 | 1.280 | 1.283 |
| `38f0ca76a` | 1.277 | 1.276 | 1.241 | 1.252 | 1.256 | 1.231 | 1.303 | 1.314 | 1.315 |
| `8bb56347d` | 1.287 | 1.303 | 1.302 | 1.276 | 1.278 | 1.284 | 1.259 | 1.241 | 1.251 |
| `849901b8d` | 1.211 | 1.221 | 1.237 | 1.291 | 1.295 | 1.229 | 1.263 | 1.268 | 1.294 |
| `731d598c1` | 1.276 | 1.221 | 1.269 | 1.278 | 1.273 | 1.267 | 1.282 | 1.286 | 1.228 |
| `04414dcfd` | 1.049 | 1.076 | 1.001 | 1.073 | 1.068 | 1.087 | 1.080 | 1.051 | 1.021 |
