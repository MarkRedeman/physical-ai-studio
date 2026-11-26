# Physical AI Studio — changes since v0.3.0

**Unreleased · October 8–November 26, 2026**

Application-facing changes between `app/v0.3.0` and `main` at `54b0d16df` (November 26, 2026). Includes the Studio UI, backend, CLI, and deployment workflows, plus policy improvements available through Studio. Library-only APIs, training engines, and benchmark tooling are excluded.

Each change credits the GitHub PR author. Grouped changes list the PR and author for each contribution; commit co-authors and reviewers are not listed.

## Highlights

- **One workspace for recording, replay, and inference.** Switch workflows without leaving the session, load or swap environments, datasets, and models, and see device status and recovery controls. ([#1312] by [@RHeckerIntel])
- **MuJoCo simulation inside Studio.** Start and stop simulated robots, view their 3D scenes and cameras, and use them for recording and inference. ([#1301] by [@maxxgx])
- **Optional AWS Batch training.** Submit cloud training jobs with live logs and metrics, cancellation, restart recovery, and automatic artifact downloads. Requires explicitly enabling AWS integration. ([#1211] by [@mpryahin])
- **Hugging Face Hub transfers.** Inspect, import, and export datasets and models through the Studio CLI, with resumable transfers and dry-run support. ([#1385] by [@MarkRedeman])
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

### Simulation

- Added simulation launch controls from robot and environment views, with scene selection, optional seed, progress, logs, and cancellation. ([#1301] by [@maxxgx])
- Added embedded 3D viewers and simulation cameras that follow the simulation’s address across restarts; active sessions also reconnect when a simulation restarts at another address. ([#1301], [#1444] by [@maxxgx])
- Recording and inference can offer to start a required simulation. ([#1301] by [@maxxgx])
- Added a running-simulations list in the footer and headless camera rendering support in Docker. ([#1301] by [@maxxgx])

### Datasets and video

- Added an episode grid, resizable viewing panes, and video previews when hovering over episode thumbnails. ([#1295], [#1375] by [@dwesolow])
- Added selection of the camera used for dataset thumbnails. ([#1336] by [@dwesolow])
- Studio now remembers the last dataset used in each project. ([#1300] by [@dwesolow])
- Added editing of a recorded episode’s task. ([#1413] by [@maxxgx])
- Added a recording indicator and configurable video encoding presets. ([#1265] by [@dwesolow]; [#1306] by [@MarkRedeman])
- Improved episode-list refresh after recording and prevented browsers from replaying stale cached dataset videos. ([#1337] by [@MarkRedeman]; [#1402] by [@AlbertvanHouten])
- Improved recording finalization after failed or very short episodes. ([#1312] by [@RHeckerIntel])
- Fixed AV1 thumbnail decoding and restricted recording codecs to supported formats. ([#1318] by [@MarkRedeman]; [#1269] by [@AlbertvanHouten])

### Training and model management

- Added **local GPU selection** in the training wizard. ([#1421] by [@Daankrol])
- The training wizard now lists Studio-supported policies and export formats available on the selected training target. ([#1294] by [@AlbertvanHouten])
- Added custom model names and model renaming. ([#1372] by [@MarkRedeman])
- Automatically select the dataset when a project has only one. ([#1374] by [@MarkRedeman])
- Reorganized training parameters and optional settings. ([#1465] by [@AlbertvanHouten])
- Added validation action-error charts in dataset units, showing mean and per-joint errors alongside loss and learning rate. ([#1473] by [@Daankrol])
- Improved metric charts with series controls, synchronized tooltips, and contextual help. ([#1473] by [@Daankrol]; [#1479] by [@MarkRedeman])
- Validation charts now explain that validation metrics are a sanity check—not a measure of task success. ([#1473] by [@Daankrol])
- Post-training export now uses the best policy checkpoint rather than the last training state. ([#1339] by [@MarkRedeman])
- Added `physicalai-studio models export` to export an existing model checkpoint. ([#1364] by [@MarkRedeman])
- Fixed interrupted metric and log streams and preserved buffered events. ([#1454], [#1455], [#1456] by [@AlbertvanHouten])
- Fixed layout problems with long training status messages, model download controls, and training target details. ([#1457], [#1458], [#1464] by [@AlbertvanHouten])
- Training and import workers now start on demand instead of loading their dependencies at application startup. ([#1321] by [@AlbertvanHouten])

### Policy training and export in Studio

- Added multi-task ACT training and task selection during inference. Task mappings are preserved when loading or resuming a checkpoint. ([#1471] by [@Daankrol])
- Added Pi0.5 ExecuTorch export where the selected training target reports support for that format. ([#1368] by [@daniil-lyakhov])
- Fixed missing or repeated start noise in applicable SmolVLA and Pi0.5 exports, restoring fresh noise during inference when random input noise is enabled. ([#1409], [#1414] by [@Daankrol])
- Fixed non-finite SmolVLA and RLDX-1 actions in reduced-precision OpenVINO inference. ([#1407] by [@eugene123tw]; [#1415] by [@Daankrol])
- Improved XR0 training initialization, preprocessing, and dataset statistics handling. ([#1276], [#1324] by [@daniil-lyakhov])
- Fixed RLDX-1 handling of padded actions at episode boundaries and loading of older Pi0.5 checkpoint vision keys. ([#1288] by [@johyeongseob]; [#1340] by [@Daankrol])
- Fixed SmolVLA camera mapping so empty camera slots are skipped rather than trained on blank images. ([#1470] by [@Daankrol])

### Hugging Face Hub transfers

- Added `physicalai-studio hf dataset` and `physicalai-studio hf model` commands to inspect, import, and export supported assets. ([#1385] by [@MarkRedeman])
- Added dry-run, JSON output, and resumable-transfer options. ([#1385] by [@MarkRedeman])
- New export repositories are private by default, with an explicit option to make them public. ([#1385] by [@MarkRedeman])
- Added manifest-version checks when inspecting model exports, rejecting unsupported newer formats before import. ([#1494] by [@alfieroddan])

### Cloud and remote training

- Added an opt-in AWS Batch provider with dataset upload to S3, live job monitoring, cancellation, recovery after Studio restarts, and trained-model retrieval. The supplied stack scales compute to zero when idle; storage charges still apply. ([#1211] by [@mpryahin])
- Added robot identity provisioning and deprovisioning through AWS IoT certificates and Greengrass, allowing Studio to obtain temporary AWS credentials. ([#1422] by [@mpryahin])
- Simplified connecting to a deployed cloud stack. ([#1422] by [@mpryahin])
- Improved AWS Batch resource sizing, shared-memory configuration, and multi-region and availability-zone support. ([#1360], [#1370] by [@mpryahin])
- Increased EC2 trainer host memory and fixed CloudFormation mapping keys. ([#1313], [#1390] by [@AlbertvanHouten])
- Studio now automatically assigns an available local port for SSH trainer tunnels. ([#1266] by [@AlbertvanHouten])
- Proxy settings are forwarded to SSH trainers for use on restrictive networks. ([#1382] by [@girishsmurthyIntel])
- Improved recovery when remote trainers are unreachable and fixed SSH training with loopback backend defaults. ([#1303], [#1373] by [@AlbertvanHouten])

### Camera reliability and general usability

- Cameras now reconnect when they stop delivering frames, and the UI warns when a feed freezes. ([#1400] by [@AlbertvanHouten])
- Camera discovery no longer blocks the backend event loop. ([#1462] by [@AlbertvanHouten])
- Fixed malformed UVC frame intervals. ([#1394] by [@Daankrol])
- Reject invalid camera-format fingerprints. ([#1482] by [@samir-nasibli])
- Preserve explicit RealSense depth requests. ([#1495] by [@MarkRedeman])
- Added collapsible sidebars for robots, cameras, and environments. ([#1327] by [@dwesolow])
- Added application version information and a feedback form. ([#1293] by [@MarkRedeman])
- Improved backend diagnostic logging. ([#1463] by [@AlbertvanHouten])

## Compatibility and upgrade notes

- **Studio now requires Python 3.13**, dropping Python 3.12 support. ([#1312] by [@RHeckerIntel])
- This snapshot requires newer Physical AI Runtime APIs and pins a Runtime development commit in the source dependency configuration. **The v0.3.0 Runtime pairing is no longer sufficient.** Use the dependencies configured for this snapshot rather than pairing it with the old Runtime release. ([#1397] by [@AlbertvanHouten]; [#1471] by [@Daankrol]; shared Runtime dependency pin in [#1475] by [@n3puiol])
- SO-101 and Trossen integrations are now provided through plugin packages. ([#1302] by [@MarkRedeman])
- The Studio plugin SDK requirement has moved to the 0.5.x series. ([#1310] by [@AlbertvanHouten])
- **Simulation is optional.** Install the Studio `mujoco` extra to enable MuJoCo robot types and simulation controls. ([#1301] by [@maxxgx])
- **AWS integration is disabled by default.** Set `AWS_ENABLED=true` on the backend host to enable it. For production AWS authentication, use a provisioned robot identity rather than host AWS profiles; see [Remote Training](docs/07-remote-training.md). ([#1211], [#1422] by [@mpryahin])
- CUDA dependency configuration has moved from **CUDA 12.8 to CUDA 13.2**; Studio retains its `cuda` extra. Automatic SSH trainer setup requires NVIDIA driver branch 595 or newer and may require a driver upgrade and reboot. ([#1221] by [@sovrasov])
- Older Pi0.5 OpenVINO exports can be updated without retraining using `physicalai-studio models fix-pi05-noise`. Use `--copy` to keep the original model unchanged; in-place conversion keeps a backup by default and supports `--restore`. ([#1393] by [@maxxgx])
- Hugging Face transfer commands operate on **local Studio storage**, not a remote Studio server. Run them with the same storage and settings configuration as the backend. ([#1385] by [@MarkRedeman])

Studio’s package version at this snapshot still reads `0.3.0`; these notes describe unreleased changes, not the published v0.3.0 package.

## Security and maintenance

- Updated npm dependencies and applied audit fixes. ([#1296], [#1492] by [@MarkRedeman]; [#1314], [#1426], [#1451] by [@oep-renovate])
- Updated Python dependencies for security fixes, including Pillow, Hydra, setuptools, certifi, fsspec, pyasn1, dnspython, and OpenTelemetry. ([#1429], [#1431], [#1432], [#1433], [#1434], [#1435], [#1440], [#1449] by [@oep-renovate])
- Expanded simulation training-to-inference tests and added CI simulation summaries. ([#1310], [#1383] by [@AlbertvanHouten])
- Fixed API issues found by Schemathesis. ([#1268] by [@ivanzati])
- Improved container build caching and deduplicated trainer-image builds. ([#1346], [#1497], [#1498] by [@ivanzati])

**[Full repository comparison: app/v0.3.0 → 54b0d16df](https://github.com/open-edge-platform/physical-ai-studio/compare/app/v0.3.0...54b0d16df50f25143079c5e268e192f81e7a925d)** — also includes library-only changes omitted from this application changelog.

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
[#1470]: https://github.com/open-edge-platform/physical-ai-studio/pull/1470
[#1471]: https://github.com/open-edge-platform/physical-ai-studio/pull/1471
[#1473]: https://github.com/open-edge-platform/physical-ai-studio/pull/1473
[#1475]: https://github.com/open-edge-platform/physical-ai-studio/pull/1475
[#1479]: https://github.com/open-edge-platform/physical-ai-studio/pull/1479
[#1482]: https://github.com/open-edge-platform/physical-ai-studio/pull/1482
[#1492]: https://github.com/open-edge-platform/physical-ai-studio/pull/1492
[#1494]: https://github.com/open-edge-platform/physical-ai-studio/pull/1494
[#1495]: https://github.com/open-edge-platform/physical-ai-studio/pull/1495
[#1497]: https://github.com/open-edge-platform/physical-ai-studio/pull/1497
[#1498]: https://github.com/open-edge-platform/physical-ai-studio/pull/1498

[@AlbertvanHouten]: https://github.com/AlbertvanHouten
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
[@RHeckerIntel]: https://github.com/RHeckerIntel
[@samir-nasibli]: https://github.com/samir-nasibli
[@sovrasov]: https://github.com/sovrasov
