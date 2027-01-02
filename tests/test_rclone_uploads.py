import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


LIVE_PATH = Path(__file__).resolve().parents[1] / "bipod-live.py"
SPEC = importlib.util.spec_from_file_location("bipod_live_rclone_tests", LIVE_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"Could not load live recorder from {LIVE_PATH}")
LIVE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = LIVE
SPEC.loader.exec_module(LIVE)


class RcloneUploadTests(unittest.TestCase):
    def test_event_media_and_snapshots_use_remote_relative_paths(self):
        with tempfile.TemporaryDirectory(prefix="bipod-rclone-") as temp_dir:
            root = Path(temp_dir)
            output = root / "events"
            event_dir = output / "2026-12-19" / "cam_1"
            event_dir.mkdir(parents=True)
            video = event_dir / "event.mp4"
            video_muxed = event_dir / "event_muxed.mp4"
            event_snapshot = event_dir / "event_track_1_person.jpg"
            timelapse_snapshot = output / "Bipod_Timelapse" / "cam_1" / "frame.jpg"
            rclone_conf = root / "rclone.conf"
            rclone_conf.write_text("[remote]\ntype = local\n", encoding="utf-8")
            for path in (
                video,
                video_muxed,
                event_snapshot,
                timelapse_snapshot,
            ):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"test")

            completed = subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")
            with patch.object(LIVE.shutil, "which", return_value="rclone.exe"), patch.object(
                LIVE.subprocess, "run", return_value=completed
            ) as run:
                uploader = LIVE.RcloneUploader(
                    {
                        "enabled": True,
                        "destination": "remote:archive",
                        "config_file": str(rclone_conf),
                        "upload_videos": True,
                        "upload_timeout_seconds": 10,
                        "shutdown_timeout_seconds": 2,
                    },
                    output,
                )
                uploader.enqueue_event(
                    video,
                    snapshots=[event_snapshot],
                )
                uploader.enqueue_event(
                    video_muxed,
                    snapshots=[],
                )
                uploader.enqueue_snapshot(timelapse_snapshot)
                uploader.close()

            commands = [call.args[0] for call in run.call_args_list]
            uploaded = {Path(cmd[-2]).name: cmd[-1] for cmd in commands}
            self.assertEqual(len(commands), 4)
            self.assertEqual(uploaded["event.mp4"], "remote:archive/2026-12-19/cam_1/event.mp4")
            self.assertEqual(
                uploaded["event_muxed.mp4"],
                "remote:archive/2026-12-19/cam_1/event_muxed.mp4",
            )
            self.assertEqual(
                uploaded["event_track_1_person.jpg"],
                "remote:archive/2026-12-19/cam_1/event_track_1_person.jpg",
            )
            self.assertEqual(
                uploaded["frame.jpg"],
                "remote:archive/Bipod_Timelapse/cam_1/frame.jpg",
            )
            self.assertTrue(all(cmd[:3] == ["rclone.exe", "--config", str(rclone_conf)] for cmd in commands))
            self.assertTrue(all(cmd[3] == "copyto" for cmd in commands))

    def test_rclone_config_requires_destination_when_enabled(self):
        cfg = {
            "cameras": {"cam_1": {"source": "rtsp://camera"}},
            "rclone": {"enabled": True},
        }
        with patch.object(LIVE.shutil, "which", return_value="rclone.exe"):
            with self.assertRaisesRegex(ValueError, "rclone.destination"):
                LIVE.validate_config(cfg)

    def test_video_and_snapshot_upload_toggles_are_independent(self):
        with tempfile.TemporaryDirectory(prefix="bipod-rclone-toggles-") as temp_dir:
            output = Path(temp_dir) / "events"
            video = output / "event.mp4"
            snapshot = output / "event.jpg"
            video.parent.mkdir(parents=True)
            video.write_bytes(b"video")
            snapshot.write_bytes(b"snapshot")
            completed = subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")

            with patch.object(LIVE.shutil, "which", return_value="rclone.exe"), patch.object(
                LIVE.subprocess, "run", return_value=completed
            ) as run:
                uploader = LIVE.RcloneUploader(
                    {
                        "enabled": True,
                        "destination": "remote:archive",
                        "upload_videos": False,
                        "upload_snapshots": True,
                        "shutdown_timeout_seconds": 2,
                    },
                    output,
                )
                uploader.enqueue_event(video, snapshots=[snapshot])
                uploader.close()

            self.assertEqual(run.call_count, 1)
            command = run.call_args.args[0]
            self.assertEqual(command[-2], str(snapshot.resolve()))
            self.assertEqual(command[-1], "remote:archive/event.jpg")


if __name__ == "__main__":
    unittest.main()
