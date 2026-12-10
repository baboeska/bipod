    junk_filter:
      enabled: true
      min_resolution: 240

  # Paddock Camera
  cam_paddock:
    source: "http://192.168.50.30:81/stream"
    confidence: 0.55

    frame_mode: "auto"
    auto_max: 1920

    tile_size: 640
    tile_overlap: 96

    classes:
      - person

    exclude: []

    junk_filter:
      enabled: true
      min_resolution: 320
      log_interval_seconds: 120

    timelapse:
      interval_seconds: 120
      jpeg_quality: 60
```

---

# Quick Reference

| Option | Type | Default |
|----------|----------|----------|
| source | str/int | Required |
| confidence | float | detection.confidence |
| interval | float | detection.interval |
| frame_mode | auto/resize/tile | detection.frame_mode |
| auto_max | int | detection.auto_max |
| imgsz | int | detection.imgsz |
| tile_size | int | detection.tile_size |
| tile_overlap | int | detection.tile_overlap |
| classes | list[str] | detection.classes |
| exclude | list[str] | detection.exclude |
| exclude_classes | list[str] | detection.exclude_classes |
| timelapse.interval_seconds | float | global timelapse |
| timelapse.jpeg_quality | int | global timelapse |
| junk_filter.enabled | bool | junk_filter.enabled |
| junk_filter.min_resolution | int | junk_filter.min_resolution |
| junk_filter.log_interval_seconds | float | junk_filter.log_interval_seconds |

---

# Best Practice

✅ Start with only:

```yaml
source:
```

✅ Confirm detections are working.

✅ Add class filtering.

✅ Add tiling if needed.

✅ Add timelapse.

✅ Tune junk filtering.

Making one change at a time makes keeping track of things easier. Remember to restart bipod-live for reloading variables.
