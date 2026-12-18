# BIPOD Concepts

## Detection, track, and event

- **Detection:** A model's prediction that an object is present in one analyzed frame, with a class, bounding box, and confidence score.
- **Track:** A sequence of detections that the tracker associates with the same object over time. Offline video and live monitoring use tracks; still-image sorting does not.
- **Event:** A period of activity that meets the live recorder's trigger rules. The event clip can include buffered footage from before the trigger and footage recorded after it.

## Confidence and class filters

- **Confidence threshold:** The minimum score required for a detection to be considered. Raising it usually reduces weak detections, but can also miss real objects.
- **`classes`:** An allowlist of object names. In live camera overrides, an explicitly empty per-camera list matches no classes; omit the key to inherit the global policy.
- **`exclude`:** A denylist. A per-camera exclusion always rejects that class.

Filtering rules are tool-specific; see the [camera configuration guide](./cameras.md) before relying on global/per-camera precedence.

## Frame preparation

- **Resize:** Analyze a resized full frame in one pass. Usually cheaper, but small distant objects may lose detail.
- **Tile:** Analyze overlapping crops. This preserves detail across large views, at the cost of more inference work.
- **Auto:** Choose resize or tiling using the configured frame and tile limits.
- **Sampling interval:** How frequently offline video or live capture submits frames for inference. A longer interval reduces workload but may skip short events.

## Backends and models

A **backend** is the runtime that executes a model, such as TensorRT on a supported NVIDIA GPU, OpenVINO on a supported device, or RKNN on a supported Rockchip NPU. The model format, runtime package, and device must be compatible; selecting `auto` cannot convert a model to another format.

## Audio capture and muxing

A camera's captured audio is temporarily stored in the system temporary directory while FFmpeg muxes it into the event MP4; it is not saved beside the video and is deleted afterward. If FFmpeg is missing or muxing fails, the video remains but the captured audio is not retained separately.

## Archive quota and free disk

The live event archive quota counts indexed event videos and partial event videos. The filesystem's actual free-space figure also reflects timelapses and other files. Cleanup works toward the configured quota target and free-space reserve, but cannot guarantee that the disk will never fill.

## Which tool should I use?

| Goal | Tool |
|---|---|
| Sort still images into folders | `bipod-image.py` |
| Search existing video using CSV event reports and snapshots | `bipod-video.py` |
| Record event clips from connected cameras | `bipod-live.py` |
| View configured cameras, logs, and saved media in a browser | `bipod-server.py` |
