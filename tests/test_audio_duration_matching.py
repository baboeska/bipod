import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


LIVE_PATH = Path(__file__).resolve().parents[1] / "bipod-live.py"
SPEC = importlib.util.spec_from_file_location("bipod_live_audio_tests", LIVE_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"Could not load live recorder from {LIVE_PATH}")
LIVE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = LIVE
SPEC.loader.exec_module(LIVE)


class AudioDurationMatchingTests(unittest.TestCase):
    def test_audio_capture_temp_file_is_outside_event_output(self):
        with tempfile.TemporaryDirectory(prefix="bipod-audio-temp-") as temp_dir:
            output = Path(temp_dir) / "events"
            output.mkdir()
            audio_temp = LIVE._new_audio_capture_temp_path(output, "cam_1", "s16le")
            try:
                with self.assertRaises(ValueError):
                    audio_temp.relative_to(output.resolve())
                self.assertEqual(audio_temp.suffix, ".pcm")
                self.assertTrue(audio_temp.exists())
            finally:
                audio_temp.unlink(missing_ok=True)

    def test_frame_rate_targets_audio_even_outside_legacy_bounds(self):
        plan = LIVE.compute_audio_duration_plan(3.5, 6.0, 60)

        self.assertTrue(plan.should_scale)
        self.assertEqual(plan.reason, "matched_audio_duration")
        self.assertAlmostEqual(plan.ratio, 3.5 / 6.0)
        self.assertAlmostEqual(plan.target_fps, 60 / 3.5)
        self.assertEqual(plan.target_dur_s, 3.5)

    def test_positive_offset_is_included_in_target_timeline(self):
        plan = LIVE.compute_audio_duration_plan(5.0, 6.0, 60, offset_s=0.5)

        self.assertAlmostEqual(plan.target_dur_s, 5.5)
        self.assertAlmostEqual(plan.target_fps, 60 / 5.5)

    @unittest.skipUnless(
        shutil.which("ffmpeg") and shutil.which("ffprobe"),
        "ffmpeg and ffprobe are required for the mux integration test",
    )
    def test_muxed_stream_durations_match_and_keep_all_frames(self):
        encoders = subprocess.run(
            ["ffmpeg", "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if "libx264" not in encoders.stdout:
            self.skipTest("FFmpeg libx264 encoder is unavailable")

        with tempfile.TemporaryDirectory(prefix="bipod-audio-duration-") as temp_dir:
            root = Path(temp_dir)
            source_video = root / "input.mp4"
            source_audio = root / "audio.wav"
            subprocess.run(
                [
                    "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    "-f", "lavfi", "-i", "testsrc=size=320x240:rate=10",
                    "-t", "6", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    str(source_video),
                ],
                check=True,
                timeout=60,
            )
            subprocess.run(
                [
                    "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000",
                    "-t", "3.5", "-c:a", "pcm_s16le", str(source_audio),
                ],
                check=True,
                timeout=60,
            )

            for offset_s in (0.0, 0.5, -0.5):
                video = root / f"output_{offset_s}.mp4"
                audio = root / f"sidecar_{offset_s}.wav"
                shutil.copy2(source_video, video)
                shutil.copy2(source_audio, audio)
                recorder = LIVE.CameraRecorder.__new__(LIVE.CameraRecorder)
                recorder.audio_cfg = {
                    "format": "wav",
                    "bitrate": "64k",
                    "offset_s": offset_s,
                }
                recorder.name = "audio-duration-test"

                result_path, mux_duration, plan, audio_muxed = recorder._mux_sidecar_audio(
                    video, audio, measured_video_dur_s=6.0, frame_count=60
                )
                target_duration = 3.5 + offset_s

                self.assertEqual(result_path, video)
                self.assertFalse(audio.exists(), "The temporary audio input should be discarded after muxing")
                self.assertTrue(
                    plan.should_scale,
                    "A ratio below the former 0.70 limit must be corrected",
                )
                self.assertTrue(audio_muxed)
                self.assertAlmostEqual(plan.target_fps, 60 / target_duration, places=3)
                self.assertIsNotNone(mux_duration)

                probe = subprocess.run(
                    [
                        "ffprobe", "-v", "error", "-show_entries",
                        "format=duration:stream=codec_type,duration,nb_frames",
                        "-of", "json", str(video),
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=10,
                )
                data = json.loads(probe.stdout)
                streams = {stream["codec_type"]: stream for stream in data["streams"]}
                self.assertEqual(int(streams["video"]["nb_frames"]), 60)
                self.assertAlmostEqual(
                    float(streams["video"]["duration"]), target_duration, delta=0.02
                )
                self.assertAlmostEqual(
                    float(streams["audio"]["duration"]), target_duration, delta=0.02
                )


if __name__ == "__main__":
    unittest.main()
