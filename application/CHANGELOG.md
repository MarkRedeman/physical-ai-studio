# Physical AI Studio — changes since v0.3.0

**Unreleased · October 8–November 26, 2026**

Application-facing changes between `app/v0.3.0` and `main` at `54b0d16df` (November 26, 2026). Includes the Studio UI, backend, CLI, and deployment workflows, plus policy improvements available through Studio. Library-only APIs, training engines, and benchmark tooling are excluded.

## Highlights

- **One workspace for recording, replay, and inference.** Switch workflows without leaving the session, load or swap environments, datasets, and models, and see device status and recovery controls. [#1312](https://github.com/open-edge-platform/physical-ai-studio/pull/1312)
- **MuJoCo simulation inside Studio.** Start and stop simulated robots, view their 3D scenes and cameras, and use them for recording and inference. [#1301](https://github.com/open-edge-platform/physical-ai-studio/pull/1301)
- **Optional AWS Batch training.** Submit cloud training jobs with live logs and metrics, cancellation, restart recovery, and automatic artifact downloads. Requires explicitly enabling AWS integration. [#1211](https://github.com/open-edge-platform/physical-ai-studio/pull/1211)
- **Hugging Face Hub transfers.** Inspect, import, and export datasets and models through the Studio CLI, with resumable transfers and dry-run support. [#1385](https://github.com/open-edge-platform/physical-ai-studio/pull/1385)
- **Multi-task ACT.** Train one ACT policy on multiple tasks and select its task during inference. [#1471](https://github.com/open-edge-platform/physical-ai-studio/pull/1471)

## New and improved workflows

### Recording, robot control, and inference

- Added a shared session workspace with **Record, Replay, and Inference** modes, configurable panels, and load, reload, swap, and unload controls.
- Added episode replay on the follower robot, including playback progress and stop controls.
- Added slowed-down, relative teleoperation for fine positioning.
- Added smoother transitions into teleoperation, replay, and model control to reduce sudden robot movements.
- Added configurable recording frequency for new datasets and configurable action rate during inference, so model execution can be matched to its training rate.
- Added device-level status and error reporting, explicit device ownership checks, and environment recovery without leaving the session.
- Recording, replay, and inference can proceed when an optional leader fails to connect; teleoperation remains unavailable until it reconnects.
- Added optional **Rerun observation logging** with settings in Studio.
- Improved robot shutdown, calibration error messages, and SO-101 joint visualization.

### Simulation

- Added simulation launch controls from robot and environment views, with scene selection, optional seed, progress, logs, and cancellation.
- Added embedded 3D viewers and simulation cameras that follow the simulation’s address across restarts.
- Recording and inference can offer to start a required simulation.
- Added a running-simulations list in the footer and headless camera rendering support in Docker.

### Datasets and video

- Added an episode grid, resizable viewing panes, and video previews when hovering over episode thumbnails.
- Added selection of the camera used for dataset thumbnails.
- Studio now remembers the last dataset used in each project.
- Added editing of a recorded episode’s task.
- Added a recording indicator and configurable video encoding presets.
- Improved episode-list refresh after recording and prevented browsers from replaying stale cached dataset videos.
- Improved recording finalization after failed or very short episodes.
- Fixed AV1 thumbnail decoding and restricted recording codecs to supported formats.

### Training and model management

- Added **local GPU selection** in the training wizard.
- The training wizard now lists Studio-supported policies and export formats available on the selected training target.
- Added custom model names and model renaming.
- Automatically select the dataset when a project has only one.
- Reorganized training parameters and optional settings.
- Added validation action-error charts in dataset units, showing mean and per-joint errors alongside loss and learning rate.
- Improved metric charts with series controls, synchronized tooltips, and contextual help.
- Validation charts now explain that validation metrics are a sanity check—not a measure of task success.
- Post-training export now uses the best policy checkpoint rather than the last training state.
- Added `physicalai-studio models export` to export an existing model checkpoint.
- Fixed interrupted metric and log streams, buffered event handling, and layout problems with long messages and download controls.
- Training and import workers now start on demand instead of loading their dependencies at application startup.

### Policy training and export in Studio

- Added multi-task ACT training and task selection during inference. Task mappings are preserved when loading or resuming a checkpoint.
- Added Pi0.5 ExecuTorch export where the selected training target reports support for that format.
- Fixed missing or repeated start noise in applicable SmolVLA and Pi0.5 exports, restoring fresh noise during inference when random input noise is enabled.
- Fixed non-finite SmolVLA and RLDX-1 actions in reduced-precision OpenVINO inference.
- Improved XR0 training initialization, preprocessing, and dataset statistics handling.
- Fixed RLDX-1 handling of padded actions at episode boundaries and loading of older Pi0.5 checkpoint vision keys.
- Fixed SmolVLA camera mapping so empty camera slots are skipped rather than trained on blank images.

### Hugging Face Hub transfers

- Added `physicalai-studio hf dataset` and `physicalai-studio hf model` commands to inspect, import, and export supported assets.
- Added dry-run, JSON output, and resumable-transfer options.
- New export repositories are private by default, with an explicit option to make them public.
- Added manifest-version checks when inspecting model exports, rejecting unsupported newer formats before import.

### Cloud and remote training

- Added an opt-in AWS Batch provider with dataset upload to S3, live job monitoring, cancellation, recovery after Studio restarts, and trained-model retrieval. The supplied stack scales compute to zero when idle; storage charges still apply.
- Added robot identity provisioning and deprovisioning through AWS IoT certificates and Greengrass, allowing Studio to obtain temporary AWS credentials.
- Simplified connecting to a deployed cloud stack.
- Improved AWS resource sizing, shared-memory configuration, and multi-region and availability-zone support.
- Studio now automatically assigns an available local port for SSH trainer tunnels.
- Proxy settings are forwarded to SSH trainers for use on restrictive networks.
- Improved recovery when remote trainers are unreachable and fixed SSH training with loopback backend defaults.

### Camera reliability and general usability

- Cameras now reconnect when they stop delivering frames, and the UI warns when a feed freezes.
- Camera discovery no longer blocks the backend event loop.
- Fixed malformed UVC frame intervals, invalid camera-format fingerprints, and explicit RealSense depth requests.
- Added collapsible sidebars for robots, cameras, and environments.
- Added application version information and a feedback form.
- Improved backend diagnostic logging.

## Compatibility and upgrade notes

- **Studio now requires Python 3.13**, dropping Python 3.12 support.
- This snapshot requires newer Physical AI Runtime APIs and pins a Runtime development commit in the source dependency configuration. **The v0.3.0 Runtime pairing is no longer sufficient.** Use the dependencies configured for this snapshot rather than pairing it with the old Runtime release.
- SO-101 and Trossen integrations are now provided through plugin packages; the Studio plugin SDK requirement has moved to the 0.5.x series.
- **Simulation is optional.** Install the Studio `mujoco` extra to enable MuJoCo robot types and simulation controls.
- **AWS integration is disabled by default.** Set `AWS_ENABLED=true` on the backend host to enable it. For production AWS authentication, use a provisioned robot identity rather than host AWS profiles; see [Remote Training](docs/07-remote-training.md).
- CUDA dependency configuration has moved from **CUDA 12.8 to CUDA 13.2**; Studio retains its `cuda` extra. Automatic SSH trainer setup requires NVIDIA driver branch 595 or newer and may require a driver upgrade and reboot.
- Older Pi0.5 OpenVINO exports can be updated without retraining using `physicalai-studio models fix-pi05-noise`. Use `--copy` to keep the original model unchanged; in-place conversion keeps a backup by default and supports `--restore`.
- Hugging Face transfer commands operate on **local Studio storage**, not a remote Studio server. Run them with the same storage and settings configuration as the backend.
- Studio’s package version at this snapshot still reads `0.3.0`; these notes describe unreleased changes, not the published v0.3.0 package.

## Security and maintenance

- Updated Python and npm dependencies to address reported vulnerabilities.
- Improved diagnostics for handled backend errors and validation of camera formats and imported model manifests.
- Expanded simulation training-to-inference tests and improved API, streaming, and recovery coverage.
- Improved container build caching and deduplicated trainer-image builds.

**[Full repository comparison: app/v0.3.0 → 54b0d16df](https://github.com/open-edge-platform/physical-ai-studio/compare/app/v0.3.0...54b0d16df50f25143079c5e268e192f81e7a925d)** — also includes library-only changes omitted from this application changelog.
