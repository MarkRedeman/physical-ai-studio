# Physical AI Studio — changes since v0.3.0

**Unreleased · October 8–December 21, 2026**

Application-facing changes between `app/v0.3.0` and `origin/main` at `df20e1be3` (December 21, 2026). Includes the Studio UI, backend, CLI, and deployment workflows, plus policy improvements available through Studio. Library-only APIs, training engines, and benchmark tooling are excluded.

Each change credits the GitHub PR author. Grouped changes list the PR and author for each contribution; commit co-authors and reviewers are not listed.

## Highlights

- **One workspace for recording, replay, and inference.** Switch workflows without leaving the session, load or swap environments, datasets, and models, and see device status and recovery controls. ([#1312] by [@RHeckerIntel])
- **MuJoCo simulation and automatic recording.** Start and stop simulated robots, view their 3D scenes and cameras, and automatically record episodes in scenes with autopilot support. ([#1301], [#1446] by [@maxxgx])
- **Add and optimize model formats without retraining.** Export an existing checkpoint from the Models page, or create an OpenVINO INT8 weight-compressed variant without replacing the original. ([#1477], [#1534] by [@MarkRedeman])
- **Train on Modal.** Deploy an NVIDIA GPU trainer from Studio, choose a GPU per job, and monitor training and retrieve the resulting model from Studio. ([#1466], [#1522] by [@AlbertvanHouten])
- **Optional AWS Batch training.** Submit cloud training jobs with live logs and metrics, cancellation, restart recovery, and automatic artifact downloads. Requires explicitly enabling AWS integration. ([#1211] by [@mpryahin])
- **Hugging Face Hub transfers.** Inspect, import, and export datasets and models through the Studio CLI, with resumable transfers and dry-run support. ([#1385] by [@MarkRedeman])
- **Train without a robot environment.** Create or import datasets without configuring hardware. Choose an environment when you start recording. ([#1348] by [@MarkRedeman])
- **Track training in Weights & Biases.** Log local and remote runs and open them from Studio. ([#1547] by [@Daankrol])
- **Real-time chunking for compatible models.** Run RTC-enabled exports in the inference workspace and include RTC settings in Runtime downloads. ([#1502] by [@maxxgx])
- **Multi-task ACT.** Train one ACT policy on multiple tasks and select its task during inference. ([#1471] by [@Daankrol])

## New and improved workflows

### Recording, robot control, and inference

- Added a shared session workspace with **Record, Replay, and Inference** modes, configurable panels, and load, reload, swap, and unload controls. ([#1312] by [@RHeckerIntel])
- Added episode replay on the follower robot, including playback progress and stop controls. ([#1312] by [@RHeckerIntel])
- Added slowed-down, relative teleoperation for fine positioning. ([#1312] by [@RHeckerIntel])
- Added smoother transitions into teleoperation, replay, and model control to reduce sudden robot movements, and increased the default goal time to reduce jitter. ([#1312] by [@RHeckerIntel]; [#1427] by [@MarkRedeman])
- Added configurable recording frequency for new datasets and configurable action rate during inference, so model execution can be matched to its training rate. ([#1312] by [@RHeckerIntel])
- Added device-level status and error reporting, explicit device ownership checks, and environment recovery without leaving the session. ([#1312] by [@RHeckerIntel])
- Recording, replay, and inference can proceed when an optional leader fails to connect; teleoperation remains unavailable until it reconnects. ([#1312] by [@RHeckerIntel])
- Added optional **Rerun observation logging** with settings in Studio. ([#1377] by [@MarkRedeman])
- Allow robot workers more time to park before forced shutdown. ([#1412] by [@maxxgx])
- Added actionable calibration errors and corrected SO-101 joint visualization. ([#1366], [#1369] by [@MarkRedeman])
- Control a connected robot using the joint sliders on its robot page. ([#1504] by [@RHeckerIntel])
- Preserve the inference task and settings when switching between workspace modes. ([#1518] by [@maxxgx])
- Run RTC-enabled exports with real-time chunking and adjustable execution horizon and guidance weight. Runtime config downloads use RTC for those exports too; other exports continue to offer synchronous and asynchronous execution. ([#1502] by [@maxxgx])
- Show the environment reload control after a runtime failure, and reject swapped leader and follower roles before connecting to hardware. ([#1630], [#1629] by [@AlbertvanHouten])
- Refresh device discovery before checking whether catalog robots are online. ([#1638] by [@soehrlein])
- Offer detected NPUs for ACT inference with the OpenVINO export. ([#1552] by [@sanksalot])
- Show actionable serial-port permission errors during robot identification and SO-101 setup. ([#1543] by [@MarkRedeman])
- List the OpenArm plugin on the Plugins page, including single-arm and bimanual leader and follower types. ([#1597] by [@maxxgx])

### Simulation

- Added simulation launch controls from robot and environment views, with scene selection, optional seed, progress, logs, and cancellation. ([#1301] by [@maxxgx])
- Added embedded 3D viewers and simulation cameras that follow the simulation’s address across restarts; active sessions also reconnect when a simulation restarts at another address. ([#1301], [#1444] by [@maxxgx])
- Recording and inference can offer to start a required simulation. ([#1301] by [@maxxgx])
- Added a running-simulations list in the footer and headless camera rendering support in Docker. ([#1301] by [@maxxgx])
- Automatically record episodes in supported simulation scenes using the simulation’s autopilot. Select it for the session without changing the saved environment. ([#1446] by [@maxxgx])
- List the MuJoCo plugin on the Plugins page. ([#1596] by [@MarkRedeman])

### Datasets and video

- Added an episode grid, resizable viewing panes, and video previews when hovering over episode thumbnails. ([#1295], [#1375] by [@dwesolow])
- Added selection of the camera used for dataset thumbnails. ([#1336] by [@dwesolow])
- Studio now remembers the last dataset used in each project. ([#1300] by [@dwesolow])
- Added editing of a recorded episode’s task. ([#1413] by [@maxxgx])
- Edit a dataset’s default task for future recordings without changing existing episode labels. ([#1601] by [@MarkRedeman])
- Create or import datasets without an environment and choose one at recording time. Deleting an environment no longer deletes its datasets. Inference and Runtime export use an existing recording environment when it is unambiguous. ([#1348] by [@MarkRedeman])
- Added a recording indicator and configurable video encoding presets. ([#1265] by [@dwesolow]; [#1306] by [@MarkRedeman])
- Improved episode-list refresh after recording and prevented browsers from replaying stale cached dataset videos. ([#1337] by [@MarkRedeman]; [#1402] by [@AlbertvanHouten])
- Improved recording finalization after failed or very short episodes. ([#1312] by [@RHeckerIntel])
- Block recording starts when the environment has no cameras, a device has failed, or disk space is too low. Explain lost episodes and distinguish a failed save from an unconfirmed outcome. ([#1505] by [@maxxgx]; [#1540] by [@Daankrol])
- Fixed AV1 thumbnail decoding and restricted recording codecs to supported formats. ([#1318] by [@MarkRedeman]; [#1269] by [@AlbertvanHouten])

### Training and model management

- Added **local GPU selection** in the training wizard. ([#1421] by [@Daankrol])
- The training wizard now lists Studio-supported policies and export formats available on the selected training target. ([#1294] by [@AlbertvanHouten])
- Added custom model names and model renaming. ([#1372] by [@MarkRedeman])
- Automatically select the dataset when a project has only one. ([#1374] by [@MarkRedeman])
- Reorganized the training dialog and grouped schedule, performance, and fine-tuning controls. When image augmentation is enabled, the dialog lists the transforms and their ranges. ([#1465] by [@AlbertvanHouten]; [#1583], [#1634] by [@MarkRedeman])
- Set a training budget in epochs or optimizer steps. The wizard estimates the equivalent epochs when possible, and step-limited runs validate at the final step even if it falls mid-epoch. ([#1577] by [@MarkRedeman])
- Configure optional [Weights & Biases tracking](docs/06-training-policies.md#weights--biases-tracking) for local and remote training, and open the run from the job view. ([#1547] by [@Daankrol])
- The trainer backend now supports distributed training across multiple Intel GPUs when the job requests multiple XPU device indices. ([#1646] by [@ugenc-intel])
- Added validation action-error charts in dataset units, showing mean and per-joint errors alongside loss and learning rate. ([#1473] by [@Daankrol])
- Improved metric charts with series controls, synchronized tooltips, and contextual help. ([#1473] by [@Daankrol]; [#1479] by [@MarkRedeman])
- Show the epoch in metric tooltips and highlight the lowest validation loss. ([#1521], [#1524] by [@MarkRedeman])
- Validation charts now explain that validation metrics are a sanity check—not a measure of task success. ([#1473] by [@Daankrol])
- Post-training export now uses the best policy checkpoint rather than the last training state. ([#1339] by [@MarkRedeman])
- Added `physicalai-studio models export` to export an existing model checkpoint. ([#1364] by [@MarkRedeman])
- Add missing model formats from a saved checkpoint, optimize OpenVINO exports to INT8 while retaining the original, or remove an export without deleting the checkpoint or training history. ([#1477], [#1528], [#1534] by [@MarkRedeman])
- When stopping training, keep the checkpoint, metrics, and selected exports by default, or discard the results. Stop also interrupts validation, and Studio shows **Stopping** while it saves the weights. ([#1533] by [@AlbertvanHouten]; [#1588] by [@Daankrol]; [#1566] by [@n3puiol])
- Hid the Retrain action and disabled local retraining requests. Historical models and job data are retained. ([#1571] by [@AlbertvanHouten])
- Serve per-policy training defaults through the API, including SmolVLA’s ordered camera slots, so the wizard uses the backend’s policy configuration. ([#1501], [#1574] by [@MarkRedeman])
- Keep historical job payloads and existing exports readable even when their stored fields or policy IDs no longer match current training requests. ([#1491] by [@MarkRedeman])
- Fixed interrupted metric and log streams and preserved buffered events. ([#1454], [#1455], [#1456] by [@AlbertvanHouten])
- Fixed layout problems with long training status messages, model download controls, and training target details. ([#1457], [#1458], [#1464] by [@AlbertvanHouten])
- Training and import workers now start on demand instead of loading their dependencies at application startup. ([#1321] by [@AlbertvanHouten])

### Policy training and export in Studio

- Added multi-task ACT training and task selection during inference. Task mappings are preserved when loading or resuming a checkpoint. ([#1471] by [@Daankrol])
- Added Pi0.5 and SmolVLA ExecuTorch exports where the selected training target reports support. Pi0.5 now converts directly to OpenVINO without an intermediate ONNX export. ([#1368] by [@daniil-lyakhov]; [#1527] by [@sovrasov])
- Fixed missing or repeated start noise in applicable SmolVLA and Pi0.5 exports, restoring fresh noise during inference when random input noise is enabled. ([#1409], [#1414] by [@Daankrol])
- Fixed non-finite SmolVLA and RLDX-1 actions in reduced-precision OpenVINO inference. ([#1407] by [@eugene123tw]; [#1415] by [@Daankrol])
- Improved XR0 training initialization, preprocessing, and dataset statistics handling. ([#1276], [#1324] by [@daniil-lyakhov])
- Fixed RLDX-1 handling of padded actions at episode boundaries and loading of older Pi0.5 checkpoint vision keys. ([#1288] by [@johyeongseob]; [#1340] by [@Daankrol])
- Fixed SmolVLA camera mapping so empty camera slots are skipped rather than trained on blank images. ([#1470] by [@Daankrol])
- Studio inference now supplies observation history to models whose export manifest declares it. ([#1488] by [@alfieroddan])
- Fixed model compilation for ACT inference, the RLDX-1 action head, the XR0 flow loop, and SmolVLA on Intel GPUs when compilation is enabled. ([#1562], [#1563], [#1564], [#1565] by [@padatta])
- Improved MolmoAct2 mixed-bfloat16 training and enabled TF32 matrix operations by default on supported NVIDIA GPUs. ([#1490] by [@alfieroddan]; [#1467] by [@Daankrol])
- Pi0.5 now uses a fixed 30,000-step learning-rate decay schedule, matching OpenPI and LeRobot. ([#1380] by [@Daankrol])

### Hugging Face Hub transfers

- Added `physicalai-studio hf dataset` and `physicalai-studio hf model` commands to inspect, import, and export supported assets. ([#1385] by [@MarkRedeman])
- Added dry-run, JSON output, and resumable-transfer options. ([#1385] by [@MarkRedeman])
- New export repositories are private by default, with an explicit option to make them public. ([#1385] by [@MarkRedeman])
- Added manifest-version checks when inspecting model exports, rejecting unsupported newer formats before import. ([#1494] by [@alfieroddan])

### Cloud and remote training

- Added [Modal remote training](modal/README.md), with per-job GPU selection, progress and metrics, cancellation, reattachment, and artifact downloads. Deployment settings are carried into the trainer image. ([#1466], [#1522] by [@AlbertvanHouten]; [#1551] by [@sanksalot])
- Added an opt-in AWS Batch provider with dataset upload to S3, live job monitoring, cancellation, recovery after Studio restarts, and trained-model retrieval. The supplied stack scales compute to zero when idle; storage charges still apply. ([#1211] by [@mpryahin])
- Added robot identity provisioning and deprovisioning through AWS IoT certificates and Greengrass, allowing Studio to obtain temporary AWS credentials. ([#1422] by [@mpryahin])
- Simplified connecting to a deployed cloud stack. ([#1422] by [@mpryahin])
- Improved AWS Batch resource sizing, shared-memory configuration, and multi-region and availability-zone support. ([#1360], [#1370] by [@mpryahin])
- Increased EC2 trainer host memory and fixed CloudFormation mapping keys. ([#1313], [#1390] by [@AlbertvanHouten])
- Studio now automatically assigns an available local port for SSH trainer tunnels. ([#1266] by [@AlbertvanHouten])
- Proxy settings are forwarded to SSH trainers for use on restrictive networks. ([#1382] by [@girishsmurthyIntel])
- Improved recovery when remote trainers are unreachable and fixed SSH training with loopback backend defaults. ([#1303], [#1373] by [@AlbertvanHouten])

### Camera reliability and general usability

- Added a camera alignment overlay in the Cameras page and runtime workspace. Use a recorded frame or uploaded image to line up a moved camera. ([#1569] by [@maxxgx])
- Cameras now reconnect when they stop delivering frames, and the UI warns when a feed freezes. ([#1400] by [@AlbertvanHouten])
- Release a preview camera when its frames stop so the device is not held by a stale preview. ([#1489] by [@Daankrol])
- Camera discovery no longer blocks the backend event loop. ([#1462] by [@AlbertvanHouten])
- Camera setup forms and discovery now use the camera catalog and its driver schemas. ([#1487], [#1603] by [@MarkRedeman])
- Fixed malformed UVC frame intervals. ([#1394] by [@Daankrol])
- Reject invalid camera-format fingerprints. ([#1482] by [@samir-nasibli])
- Preserve explicit RealSense depth requests. ([#1495] by [@MarkRedeman])
- Added collapsible sidebars for robots, cameras, and environments. ([#1327] by [@dwesolow])
- Added application version information and a feedback form. ([#1293] by [@MarkRedeman])
- Improved backend diagnostic logging. ([#1463] by [@AlbertvanHouten])
- Save model worker logs to a file and show full tracebacks for inference failures. ([#1503] by [@maxxgx])
- Set cache headers so browsers pick up new Studio frontend files after an upgrade. ([#1499] by [@maxxgx])
- Fixed scrolling on the Models page in Firefox. ([#1604] by [@maxxgx])
- Removed the legacy storage relocation step that could block startup on existing installations. ([#1573] by [@MarkRedeman])

## Backward compatibility and migration

This upgrade is **not a drop-in replacement for v0.3.0 clients or deployments**. Back up Studio’s database and data (found in `~/.local/share/physicalai`) before upgrading.

### REST API changes

The OpenAPI comparison against `app/v0.3.0` found **33 added and four removed documented operations**, counting the HTTP documentation stubs for WebSockets. Breaking changes are listed first.

- **Breaking — datasets:** `environment_id` is no longer part of the dataset create/read schema or dataset-import finalization request. Use `GET` or `POST /api/dataset/{dataset_id}/recording-environments` to look up or assign a recording environment. ([#1348] by [@MarkRedeman])
- **Breaking — remote trainers:** Requests use a nested `connection` object, for example `{"name":"Trainer","connection":{"connection_mode":"direct","url":"https://trainer.example.com"}}`. Move SSH fields into `connection` as well. Responses expose connection details there instead of in top-level SSH fields; top-level `url` can now be `null` for cloud targets. Handle `aws_batch` and `modal` in addition to `direct` and `ssh`. ([#1211] by [@mpryahin]; [#1466] by [@AlbertvanHouten])
- **Breaking — training jobs:** Send an explicit `training_target` of `local` or `remote` to `POST /api/jobs:train`; don’t send saved job responses back as requests. Job consumers should handle `model_export` as a new job type and read structured `issues` from responses. Local retraining via `base_model_id` is disabled; existing models and exports remain available. ([#1491], [#1477] by [@MarkRedeman]; [#1211] by [@mpryahin]; [#1571] by [@AlbertvanHouten])
- **Breaking — Hugging Face access checks:** Replace `GET /api/policies/{policy}/huggingface-access` with `GET /api/policies/{policy}/training-backend/{backend}/huggingface-access`. Pass `local` or the target’s connection mode and handle the new `unverified` status. ([#1522] by [@AlbertvanHouten])
- **Breaking — runtime sessions:** The REST list and count routes (`GET /api/runtime/sessions` and `GET /api/runtime/sessions/count`) were removed; subscribe to `/api/runtime/sessions/ws` instead. Stop sessions by ID using `POST /api/runtime/sessions/{session_id}/stop`. The project runtime socket at `/api/projects/{project_id}/runtime/ws` keeps its URL but uses a new command and acknowledgement protocol and binary observation frames. See the [runtime session architecture](docs/explanation/runtime-session-architecture.md). ([#1312] by [@RHeckerIntel])
- **Datasets:** `PATCH /api/dataset/{dataset_id}/episodes/{episode_index}` edits an episode’s task. The existing dataset `PUT` accepts `default_task` alongside the required `name`. ([#1413] by [@maxxgx]; [#1601] by [@MarkRedeman])
- **Models:** `PATCH /api/models/{model_id}` renames a model. Model routes also accept export and optimization jobs and allow deleting an export or a specific variant without deleting the checkpoint. ([#1372], [#1477], [#1528], [#1534] by [@MarkRedeman])
- **Training:** `GET /api/policies/available` and `/api/policies/backends` support target-specific discovery, and `GET /api/policies/{policy}/default-training-config` exposes defaults. The training request supports `max_steps`; set `max_epochs` to `null` for a step budget because a non-null epoch budget takes precedence. The job interrupt endpoint accepts `keep_checkpoints=true`; the API default is `false`, even though the UI checks **Keep model weights** by default. ([#1294], [#1533] by [@AlbertvanHouten]; [#1501], [#1577] by [@MarkRedeman])
- **Cameras:** `/api/cameras/catalog` and its per-driver `schema`, `discover`, and `formats` routes expose driver capabilities. Generated clients should no longer treat camera payloads as a closed union: the schema now includes a dynamic driver and payload model. ([#1301] by [@maxxgx]; [#1603] by [@MarkRedeman])
- **Simulation, providers, and system:** Added simulation lifecycle, logs, events, and project simulation-camera routes; AWS and Modal provider discovery and setup routes; and system info and video recording preset endpoints. ([#1301] by [@maxxgx]; [#1211] by [@mpryahin]; [#1466] by [@AlbertvanHouten]; [#1293], [#1306] by [@MarkRedeman])

### Deployment and upgrade notes

- **Database downgrade restriction:** Existing dataset assignments are migrated to recording-environment associations, and deleting an environment no longer deletes its datasets. Downgrading the database requires exactly one recording environment per dataset; restore a pre-upgrade backup if that condition no longer holds. ([#1348] by [@MarkRedeman])
- **Studio now requires Python 3.13**, dropping Python 3.12 support. ([#1312] by [@RHeckerIntel])
- **The v0.3.0 Runtime pairing is no longer sufficient.** This snapshot requires Physical AI Runtime `>=0.4.1.dev54,<0.5` and pins a development commit for source installs. Use the snapshot’s dependency configuration. ([#1397] by [@AlbertvanHouten]; [#1488] by [@alfieroddan]; shared Runtime dependency updates in [#1496] by [@n3puiol] and [#1557] by [@samet-akcay])
- SO-101 and Trossen integrations are now provided through plugin packages. ([#1302] by [@MarkRedeman])
- The Studio plugin SDK requirement is now `>=0.6.1.dev0,<0.7`. Source installs pin the SDK and Runtime to the same commit for camera catalog support. ([#1446] by [@maxxgx]; [#1603] by [@MarkRedeman])
- **Simulation is optional.** Install the MuJoCo plugin (0.6.1 or later in the 0.6.x series), for example via the Studio `mujoco` extra, to enable simulated robots. ([#1301], [#1446] by [@maxxgx]; [#1596] by [@MarkRedeman])
- **AWS integration is disabled by default.** Set `AWS_ENABLED=true` on the backend host to enable it. For production AWS authentication, use a provisioned robot identity rather than host AWS profiles; see [Remote Training](docs/07-remote-training.md). ([#1211], [#1422] by [@mpryahin])
- CUDA dependency configuration has moved from **CUDA 12.8 to CUDA 13.2**; Studio retains its `cuda` extra. Automatic SSH trainer setup requires NVIDIA driver branch 595 or newer and may require a driver upgrade and reboot. ([#1221] by [@sovrasov])
- **Modal requires a loopback-bound backend** and credentials configured for the Studio backend process. See [Train on Modal](modal/README.md). ([#1466], [#1522] by [@AlbertvanHouten])
- Update remote trainers or cloud runners to use **Stop** with **Keep model weights**; older versions may continue training to completion. ([#1533] by [@AlbertvanHouten])
- The temporary `physicalai-studio models fix-pi05-noise` command was removed before release. To update an older Pi0.5 OpenVINO export, export it again from its saved checkpoint with the newer exporter. ([#1393] by [@maxxgx]; [#1527] by [@sovrasov])
- Hugging Face transfer commands operate on **local Studio storage**, not a remote Studio server. Run them with the same storage and settings configuration as the backend. ([#1385] by [@MarkRedeman])
- **Weights & Biases credentials:** Studio stores the configured API key in plaintext in `settings.json`. On AWS Batch, it is also visible to users who can read the job record and may appear in CloudTrail logs. See the [tracking setup notes](docs/06-training-policies.md#weights--biases-tracking) before enabling it. ([#1547] by [@Daankrol])

Studio’s package version at this snapshot still reads `0.3.0`; these notes describe unreleased changes, not the published v0.3.0 package.

## Security and maintenance

- Updated npm dependencies and applied audit fixes. ([#1296], [#1492] by [@MarkRedeman]; [#1314], [#1426], [#1451], [#1530], [#1617], [#1622] by [@oep-renovate])
- Updated Python dependencies for security fixes, including Pillow, Hydra, setuptools, certifi, fsspec, pyasn1, dnspython, and OpenTelemetry. ([#1429], [#1431], [#1432], [#1433], [#1434], [#1435], [#1440], [#1449] by [@oep-renovate])
- Expanded simulation training-to-inference tests and added CI simulation summaries. ([#1310], [#1383] by [@AlbertvanHouten])
- Fixed API issues found by Schemathesis. ([#1268] by [@ivanzati])
- Improved container build caching and deduplicated trainer-image builds. ([#1346], [#1497], [#1498] by [@ivanzati])
- Added source archives for daily container builds. ([#1624] by [@AlexanderBarabanov])
- Updated the UI development and build toolchain to Node.js 26 and npm 12. ([#1539] by [@oep-renovate]; [#1568] by [@MarkRedeman])

**[Full repository comparison: app/v0.3.0 → df20e1be3](https://github.com/open-edge-platform/physical-ai-studio/compare/app/v0.3.0...df20e1be35f06a3ab6ca0fb32e296baac043bffe)** · [Changes since the previous changelog snapshot](https://github.com/open-edge-platform/physical-ai-studio/compare/cd589f8e5db39473f5316971292fa364804209af...df20e1be35f06a3ab6ca0fb32e296baac043bffe). Both comparisons include library-only changes omitted here.

[#1211]: https://github.com/open-edge-platform/physical-ai-studio/pull/1211
[#1221]: https://github.com/open-edge-platform/physical-ai-studio/pull/1221
[#1265]: https://github.com/open-edge-platform/physical-ai-studio/pull/1265
[#1266]: https://github.com/open-edge-platform/physical-ai-studio/pull/1266
[#1268]: https://github.com/open-edge-platform/physical-ai-studio/pull/1268
[#1269]: https://github.com/open-edge-platform/physical-ai-studio/pull/1269
[#1276]: https://github.com/open-edge-platform/physical-ai-studio/pull/1276
[#1288]: https://github.com/open-edge-platform/physical-ai-studio/pull/1288
[#1293]: https://github.com/open-edge-platform/physical-ai-studio/pull/1293
[#1294]: https://github.com/open-edge-platform/physical-ai-studio/pull/1294
[#1295]: https://github.com/open-edge-platform/physical-ai-studio/pull/1295
[#1296]: https://github.com/open-edge-platform/physical-ai-studio/pull/1296
[#1300]: https://github.com/open-edge-platform/physical-ai-studio/pull/1300
[#1301]: https://github.com/open-edge-platform/physical-ai-studio/pull/1301
[#1302]: https://github.com/open-edge-platform/physical-ai-studio/pull/1302
[#1303]: https://github.com/open-edge-platform/physical-ai-studio/pull/1303
[#1306]: https://github.com/open-edge-platform/physical-ai-studio/pull/1306
[#1310]: https://github.com/open-edge-platform/physical-ai-studio/pull/1310
[#1312]: https://github.com/open-edge-platform/physical-ai-studio/pull/1312
[#1313]: https://github.com/open-edge-platform/physical-ai-studio/pull/1313
[#1314]: https://github.com/open-edge-platform/physical-ai-studio/pull/1314
[#1318]: https://github.com/open-edge-platform/physical-ai-studio/pull/1318
[#1321]: https://github.com/open-edge-platform/physical-ai-studio/pull/1321
[#1324]: https://github.com/open-edge-platform/physical-ai-studio/pull/1324
[#1327]: https://github.com/open-edge-platform/physical-ai-studio/pull/1327
[#1336]: https://github.com/open-edge-platform/physical-ai-studio/pull/1336
[#1337]: https://github.com/open-edge-platform/physical-ai-studio/pull/1337
[#1339]: https://github.com/open-edge-platform/physical-ai-studio/pull/1339
[#1340]: https://github.com/open-edge-platform/physical-ai-studio/pull/1340
[#1346]: https://github.com/open-edge-platform/physical-ai-studio/pull/1346
[#1348]: https://github.com/open-edge-platform/physical-ai-studio/pull/1348
[#1360]: https://github.com/open-edge-platform/physical-ai-studio/pull/1360
[#1364]: https://github.com/open-edge-platform/physical-ai-studio/pull/1364
[#1366]: https://github.com/open-edge-platform/physical-ai-studio/pull/1366
[#1368]: https://github.com/open-edge-platform/physical-ai-studio/pull/1368
[#1369]: https://github.com/open-edge-platform/physical-ai-studio/pull/1369
[#1370]: https://github.com/open-edge-platform/physical-ai-studio/pull/1370
[#1372]: https://github.com/open-edge-platform/physical-ai-studio/pull/1372
[#1373]: https://github.com/open-edge-platform/physical-ai-studio/pull/1373
[#1374]: https://github.com/open-edge-platform/physical-ai-studio/pull/1374
[#1375]: https://github.com/open-edge-platform/physical-ai-studio/pull/1375
[#1377]: https://github.com/open-edge-platform/physical-ai-studio/pull/1377
[#1380]: https://github.com/open-edge-platform/physical-ai-studio/pull/1380
[#1382]: https://github.com/open-edge-platform/physical-ai-studio/pull/1382
[#1383]: https://github.com/open-edge-platform/physical-ai-studio/pull/1383
[#1385]: https://github.com/open-edge-platform/physical-ai-studio/pull/1385
[#1390]: https://github.com/open-edge-platform/physical-ai-studio/pull/1390
[#1393]: https://github.com/open-edge-platform/physical-ai-studio/pull/1393
[#1394]: https://github.com/open-edge-platform/physical-ai-studio/pull/1394
[#1397]: https://github.com/open-edge-platform/physical-ai-studio/pull/1397
[#1400]: https://github.com/open-edge-platform/physical-ai-studio/pull/1400
[#1402]: https://github.com/open-edge-platform/physical-ai-studio/pull/1402
[#1407]: https://github.com/open-edge-platform/physical-ai-studio/pull/1407
[#1409]: https://github.com/open-edge-platform/physical-ai-studio/pull/1409
[#1412]: https://github.com/open-edge-platform/physical-ai-studio/pull/1412
[#1413]: https://github.com/open-edge-platform/physical-ai-studio/pull/1413
[#1414]: https://github.com/open-edge-platform/physical-ai-studio/pull/1414
[#1415]: https://github.com/open-edge-platform/physical-ai-studio/pull/1415
[#1421]: https://github.com/open-edge-platform/physical-ai-studio/pull/1421
[#1422]: https://github.com/open-edge-platform/physical-ai-studio/pull/1422
[#1426]: https://github.com/open-edge-platform/physical-ai-studio/pull/1426
[#1427]: https://github.com/open-edge-platform/physical-ai-studio/pull/1427
[#1429]: https://github.com/open-edge-platform/physical-ai-studio/pull/1429
[#1431]: https://github.com/open-edge-platform/physical-ai-studio/pull/1431
[#1432]: https://github.com/open-edge-platform/physical-ai-studio/pull/1432
[#1433]: https://github.com/open-edge-platform/physical-ai-studio/pull/1433
[#1434]: https://github.com/open-edge-platform/physical-ai-studio/pull/1434
[#1435]: https://github.com/open-edge-platform/physical-ai-studio/pull/1435
[#1440]: https://github.com/open-edge-platform/physical-ai-studio/pull/1440
[#1444]: https://github.com/open-edge-platform/physical-ai-studio/pull/1444
[#1446]: https://github.com/open-edge-platform/physical-ai-studio/pull/1446
[#1449]: https://github.com/open-edge-platform/physical-ai-studio/pull/1449
[#1451]: https://github.com/open-edge-platform/physical-ai-studio/pull/1451
[#1454]: https://github.com/open-edge-platform/physical-ai-studio/pull/1454
[#1455]: https://github.com/open-edge-platform/physical-ai-studio/pull/1455
[#1456]: https://github.com/open-edge-platform/physical-ai-studio/pull/1456
[#1457]: https://github.com/open-edge-platform/physical-ai-studio/pull/1457
[#1458]: https://github.com/open-edge-platform/physical-ai-studio/pull/1458
[#1462]: https://github.com/open-edge-platform/physical-ai-studio/pull/1462
[#1463]: https://github.com/open-edge-platform/physical-ai-studio/pull/1463
[#1464]: https://github.com/open-edge-platform/physical-ai-studio/pull/1464
[#1465]: https://github.com/open-edge-platform/physical-ai-studio/pull/1465
[#1466]: https://github.com/open-edge-platform/physical-ai-studio/pull/1466
[#1467]: https://github.com/open-edge-platform/physical-ai-studio/pull/1467
[#1470]: https://github.com/open-edge-platform/physical-ai-studio/pull/1470
[#1471]: https://github.com/open-edge-platform/physical-ai-studio/pull/1471
[#1473]: https://github.com/open-edge-platform/physical-ai-studio/pull/1473
[#1477]: https://github.com/open-edge-platform/physical-ai-studio/pull/1477
[#1479]: https://github.com/open-edge-platform/physical-ai-studio/pull/1479
[#1482]: https://github.com/open-edge-platform/physical-ai-studio/pull/1482
[#1487]: https://github.com/open-edge-platform/physical-ai-studio/pull/1487
[#1488]: https://github.com/open-edge-platform/physical-ai-studio/pull/1488
[#1489]: https://github.com/open-edge-platform/physical-ai-studio/pull/1489
[#1490]: https://github.com/open-edge-platform/physical-ai-studio/pull/1490
[#1491]: https://github.com/open-edge-platform/physical-ai-studio/pull/1491
[#1492]: https://github.com/open-edge-platform/physical-ai-studio/pull/1492
[#1494]: https://github.com/open-edge-platform/physical-ai-studio/pull/1494
[#1495]: https://github.com/open-edge-platform/physical-ai-studio/pull/1495
[#1496]: https://github.com/open-edge-platform/physical-ai-studio/pull/1496
[#1497]: https://github.com/open-edge-platform/physical-ai-studio/pull/1497
[#1498]: https://github.com/open-edge-platform/physical-ai-studio/pull/1498
[#1499]: https://github.com/open-edge-platform/physical-ai-studio/pull/1499
[#1501]: https://github.com/open-edge-platform/physical-ai-studio/pull/1501
[#1502]: https://github.com/open-edge-platform/physical-ai-studio/pull/1502
[#1503]: https://github.com/open-edge-platform/physical-ai-studio/pull/1503
[#1504]: https://github.com/open-edge-platform/physical-ai-studio/pull/1504
[#1505]: https://github.com/open-edge-platform/physical-ai-studio/pull/1505
[#1518]: https://github.com/open-edge-platform/physical-ai-studio/pull/1518
[#1521]: https://github.com/open-edge-platform/physical-ai-studio/pull/1521
[#1522]: https://github.com/open-edge-platform/physical-ai-studio/pull/1522
[#1524]: https://github.com/open-edge-platform/physical-ai-studio/pull/1524
[#1527]: https://github.com/open-edge-platform/physical-ai-studio/pull/1527
[#1528]: https://github.com/open-edge-platform/physical-ai-studio/pull/1528
[#1530]: https://github.com/open-edge-platform/physical-ai-studio/pull/1530
[#1533]: https://github.com/open-edge-platform/physical-ai-studio/pull/1533
[#1534]: https://github.com/open-edge-platform/physical-ai-studio/pull/1534
[#1539]: https://github.com/open-edge-platform/physical-ai-studio/pull/1539
[#1540]: https://github.com/open-edge-platform/physical-ai-studio/pull/1540
[#1543]: https://github.com/open-edge-platform/physical-ai-studio/pull/1543
[#1547]: https://github.com/open-edge-platform/physical-ai-studio/pull/1547
[#1551]: https://github.com/open-edge-platform/physical-ai-studio/pull/1551
[#1552]: https://github.com/open-edge-platform/physical-ai-studio/pull/1552
[#1557]: https://github.com/open-edge-platform/physical-ai-studio/pull/1557
[#1562]: https://github.com/open-edge-platform/physical-ai-studio/pull/1562
[#1563]: https://github.com/open-edge-platform/physical-ai-studio/pull/1563
[#1564]: https://github.com/open-edge-platform/physical-ai-studio/pull/1564
[#1565]: https://github.com/open-edge-platform/physical-ai-studio/pull/1565
[#1566]: https://github.com/open-edge-platform/physical-ai-studio/pull/1566
[#1568]: https://github.com/open-edge-platform/physical-ai-studio/pull/1568
[#1569]: https://github.com/open-edge-platform/physical-ai-studio/pull/1569
[#1571]: https://github.com/open-edge-platform/physical-ai-studio/pull/1571
[#1573]: https://github.com/open-edge-platform/physical-ai-studio/pull/1573
[#1574]: https://github.com/open-edge-platform/physical-ai-studio/pull/1574
[#1577]: https://github.com/open-edge-platform/physical-ai-studio/pull/1577
[#1583]: https://github.com/open-edge-platform/physical-ai-studio/pull/1583
[#1588]: https://github.com/open-edge-platform/physical-ai-studio/pull/1588
[#1596]: https://github.com/open-edge-platform/physical-ai-studio/pull/1596
[#1597]: https://github.com/open-edge-platform/physical-ai-studio/pull/1597
[#1601]: https://github.com/open-edge-platform/physical-ai-studio/pull/1601
[#1603]: https://github.com/open-edge-platform/physical-ai-studio/pull/1603
[#1604]: https://github.com/open-edge-platform/physical-ai-studio/pull/1604
[#1617]: https://github.com/open-edge-platform/physical-ai-studio/pull/1617
[#1622]: https://github.com/open-edge-platform/physical-ai-studio/pull/1622
[#1624]: https://github.com/open-edge-platform/physical-ai-studio/pull/1624
[#1629]: https://github.com/open-edge-platform/physical-ai-studio/pull/1629
[#1630]: https://github.com/open-edge-platform/physical-ai-studio/pull/1630
[#1634]: https://github.com/open-edge-platform/physical-ai-studio/pull/1634
[#1638]: https://github.com/open-edge-platform/physical-ai-studio/pull/1638
[#1646]: https://github.com/open-edge-platform/physical-ai-studio/pull/1646

[@AlbertvanHouten]: https://github.com/AlbertvanHouten
[@AlexanderBarabanov]: https://github.com/AlexanderBarabanov
[@alfieroddan]: https://github.com/alfieroddan
[@Daankrol]: https://github.com/Daankrol
[@daniil-lyakhov]: https://github.com/daniil-lyakhov
[@dwesolow]: https://github.com/dwesolow
[@eugene123tw]: https://github.com/eugene123tw
[@girishsmurthyIntel]: https://github.com/girishsmurthyIntel
[@ivanzati]: https://github.com/ivanzati
[@johyeongseob]: https://github.com/johyeongseob
[@MarkRedeman]: https://github.com/MarkRedeman
[@maxxgx]: https://github.com/maxxgx
[@mpryahin]: https://github.com/mpryahin
[@n3puiol]: https://github.com/n3puiol
[@oep-renovate]: https://github.com/oep-renovate
[@padatta]: https://github.com/padatta
[@RHeckerIntel]: https://github.com/RHeckerIntel
[@samet-akcay]: https://github.com/samet-akcay
[@samir-nasibli]: https://github.com/samir-nasibli
[@sanksalot]: https://github.com/sanksalot
[@soehrlein]: https://github.com/soehrlein
[@sovrasov]: https://github.com/sovrasov
[@ugenc-intel]: https://github.com/ugenc-intel
