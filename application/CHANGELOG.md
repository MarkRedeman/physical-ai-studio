# Physical AI Studio — changes since v0.3.0

**Unreleased · October 8–November 26, 2026**

This changelog covers **138 commits** between `app/v0.3.0` and `main` at `54b0d16df`. Local `main` matches GitHub’s current `main`. Routine dependency and CI changes are consolidated below.

## Highlights

- **One workspace for recording, replay, and inference.** Switch workflows without leaving the session, load or swap environments, datasets, and models, and see device status and recovery controls. [#1312](https://github.com/open-edge-platform/physical-ai-studio/pull/1312)
- **MuJoCo simulation inside Studio.** Start and stop simulated robots, view their 3D scenes and cameras, and use them for recording and inference. [#1301](https://github.com/open-edge-platform/physical-ai-studio/pull/1301)
- **AWS Batch training.** Submit cloud training jobs with live logs and metrics, cancellation, restart recovery, and automatic artifact downloads. [#1211](https://github.com/open-edge-platform/physical-ai-studio/pull/1211)
- **Hugging Face Hub transfers.** Inspect, import, and export datasets and models through the Studio CLI, with resumable transfers and dry-run support. [#1385](https://github.com/open-edge-platform/physical-ai-studio/pull/1385)
- **Multi-task ACT.** Train one ACT policy on multiple tasks and select its task during inference. [#1471](https://github.com/open-edge-platform/physical-ai-studio/pull/1471)
- **Native LeRobot training engines.** Train supported LeRobot policies using their native training recipes in isolated environments and package them for Runtime inference. [#1475](https://github.com/open-edge-platform/physical-ai-studio/pull/1475)

## Studio application

### Recording, robot control, and inference

- Added a shared session workspace with **Record, Replay, and Inference** modes, configurable panels, and load, reload, swap, and unload controls.
- Added episode replay on the follower robot, including playback progress and stop controls.
- Added slowed-down, relative teleoperation for fine positioning.
- Added smoother transitions into teleoperation, replay, and model control to reduce sudden robot movements.
- Added configurable recording frequency for new datasets and configurable action rate during inference.
- Added device-level status and error reporting, explicit device ownership checks, and environment recovery without leaving the session.
- Recording, replay, and inference can proceed when an optional leader fails to connect; teleoperation remains unavailable until it reconnects.
- Added optional **Rerun observation logging** with settings in Studio.
- Improved robot shutdown, calibration error messages, and SO-101 joint visualization.

### Simulation

- Added simulation launch controls with scene selection, optional seed, progress, logs, and cancellation.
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
- Discover supported policies for each training target rather than relying on a fixed UI list.
- Added custom model names and model renaming.
- Automatically select the dataset when a project has only one.
- Reorganized training parameters and optional settings.
- Added clearer action-error charts, learning-rate discovery, series controls, synchronized tooltips, and contextual chart help.
- Validation charts now explain that validation metrics are a sanity check—not a measure of task success.
- Export now uses the best policy checkpoint.
- Added `physicalai-studio models export` to export an existing model checkpoint.
- Fixed interrupted metric and log streams, buffered event handling, and layout problems with long messages and download controls.
- Training and import workers now start on demand.

### Cloud and remote training

- Added an AWS Batch provider with dataset upload to S3 and trained-model retrieval.
- Added robot identity provisioning and deprovisioning through AWS IoT certificates and Greengrass, allowing Studio to obtain temporary AWS credentials.
- Simplified connecting to a deployed cloud stack.
- Improved AWS resource sizing, shared-memory configuration, and multi-region and availability-zone support.
- Automatically assign an available local port for SSH trainer tunnels.
- Forward proxy settings to SSH trainers.
- Improved recovery when remote trainers are unreachable and fixed SSH training with loopback backend defaults.

### Camera reliability and general usability

- Reconnect cameras that stop delivering frames and warn when a feed freezes.
- Move camera discovery off the backend event loop.
- Fixed malformed UVC frame intervals, invalid camera-format fingerprints, and explicit RealSense depth requests.
- Added collapsible sidebars for robots, cameras, and environments.
- Added application version information and a feedback form.
- Improved backend diagnostic logging.

## `physicalai-train` library

- Added an extensible **engine API**, `pai train`, and `pai engine` commands for native framework training and environment management.
- Added a LeRobot policy plugin supporting verified **ACT, Diffusion, SmolVLA, and Pi0.5** workflows, using locked, accelerator-specific worker environments.
- Added multi-task ACT training and export, preserving task mappings across checkpoint loading and resumed training.
- Added validation action error in dataset units, including per-joint errors and correct weighting of valid action steps.
- Added Kahan-compensated AdamW for bf16 policies, with fused CUDA and XPU update paths.
- Added **Pi0.5 ExecuTorch export support**.
- Added explicit start-noise inputs to applicable SmolVLA and Pi0.5 exports, fixing missing or repeated noise during exported inference.
- Added a CLI converter for older Pi0.5 OpenVINO exports without retraining.
- Fixed non-finite SmolVLA and RLDX-1 outputs in reduced-precision OpenVINO inference.
- Improved XR0 preprocessing, statistics collection, configuration, and training initialization.
- Fixed RLDX-1 episode-end action-padding masks and older Pi0.5 checkpoint vision keys.
- Added `HistoryGym` for policies that require externally supplied observation history.
- Improved optional-dependency loading and pinned-memory handling for observation batches.
- Refreshed SnapFlow configuration names and documentation.

## Compatibility and upgrade notes

- **Studio now requires Python 3.13**, dropping Python 3.12 support. The library declares Python 3.12–3.14 support.
- Current `main` requires newer Physical AI Runtime APIs and pins a Runtime development commit. **The v0.3.0 Runtime pairing is no longer sufficient.**
- SO-101 and Trossen integrations are now provided through plugin packages; the Studio plugin SDK requirement has moved to the 0.5.x series.
- MuJoCo simulation is optional and requires the Studio `mujoco` extra.
- CUDA dependency configuration has moved from **CUDA 12.8 to CUDA 13.2**. The library accelerator extra is now `cu132`; Studio retains its `cuda` extra.
- `Trainer.export()` now requires an explicit backend.
- Older Pi0.5 OpenVINO exports can be updated using `physicalai-studio models fix-pi05-noise`, with copy, backup, and restore options.
- Hugging Face transfer commands operate on **local Studio storage**, not a remote Studio server.
- Both package versions on `main` still read `0.3.0`; these notes describe unreleased changes, not the published v0.3.0 packages.

## Security and maintenance

- Updated Python and npm dependencies to address reported vulnerabilities.
- Hardened native-engine worker validation and LeRobot checkpoint processor loading.
- Expanded simulation training-to-inference tests and improved API, streaming, and recovery coverage.
- Improved container build caching and deduplicated trainer-image builds.

**[Full commit comparison: app/v0.3.0 → 54b0d16df](https://github.com/open-edge-platform/physical-ai-studio/compare/app/v0.3.0...54b0d16df50f25143079c5e268e192f81e7a925d)**
