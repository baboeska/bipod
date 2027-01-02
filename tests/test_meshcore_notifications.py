import importlib.util
import sys
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import patch


LIVE_PATH = Path(__file__).resolve().parents[1] / "bipod-live.py"
SPEC = importlib.util.spec_from_file_location("bipod_live", LIVE_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"Could not load live recorder from {LIVE_PATH}")
LIVE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = LIVE
SPEC.loader.exec_module(LIVE)


class MeshCoreNotificationTests(unittest.TestCase):
    def test_new_tracks_are_sent_to_both_notifiers_once(self):
        meshtastic = LIVE.MeshtasticNotifier(
            {"meshtastic": {"enabled": True, "classes": ["person"]}}
        )
        meshcore = LIVE.MeshCoreNotifier(
            {"meshcore": {"enabled": True, "classes": ["person"]}}
        )
        ledger = LIVE.TrackLedger(
            writer=None,
            notifier=LIVE.CompositeNotifier(meshtastic, meshcore),
        )

        ledger.update("driveway", 1, [(7, "Person")], now_mono=1.0)
        ledger.update("driveway", 1, [(7, "Person")], now_mono=2.0)

        self.assertIn("Person on driveway (#7)", meshtastic._q.get_nowait())
        self.assertTrue(meshtastic._q.empty())
        self.assertIn("person on driveway (#7)", meshcore._q.get_nowait())
        self.assertTrue(meshcore._q.empty())

    def test_meshtastic_worker_sends_through_serial_interface(self):
        sent = []
        send_complete = threading.Event()
        serial_module = types.ModuleType("meshtastic.serial_interface")

        class FakeSerialInterface:
            def __init__(self, port=None):
                self.port = port
                self.closed = False

            def sendText(self, message, channelIndex):
                sent.append((message, channelIndex))
                send_complete.set()

            def close(self):
                self.closed = True

        serial_module.SerialInterface = FakeSerialInterface
        meshtastic_module = types.ModuleType("meshtastic")
        meshtastic_module.__path__ = []
        meshtastic_module.serial_interface = serial_module
        notifier = LIVE.MeshtasticNotifier(
            {
                "meshtastic": {
                    "enabled": True,
                    "port": "COM4",
                    "channel_index": 2,
                }
            }
        )
        notifier._q.put_nowait("Bipod: person on driveway (#7)")

        with patch.dict(
            sys.modules,
            {
                "meshtastic": meshtastic_module,
                "meshtastic.serial_interface": serial_module,
            },
        ):
            worker = threading.Thread(target=notifier._worker)
            worker.start()
            self.assertTrue(send_complete.wait(timeout=2.0))
            notifier._stop.set()
            worker.join(timeout=2.0)

        self.assertFalse(worker.is_alive())
        self.assertEqual(sent, [("Bipod: person on driveway (#7)", 2)])

    def test_class_filter_normalizes_names_and_applies_cooldown(self):
        meshcore = LIVE.MeshCoreNotifier(
            {
                "meshcore": {
                    "enabled": True,
                    "classes": [" person "],
                    "cooldown_seconds": 5,
                }
            }
        )

        meshcore.notify("driveway", "dog", 1)
        meshcore.notify("driveway", " Person ", 2)
        meshcore.notify("driveway", "person", 3)

        self.assertEqual(meshcore._q.qsize(), 1)
        self.assertIn("(#2)", meshcore._q.get_nowait())

    def test_full_queue_does_not_consume_camera_cooldown(self):
        meshcore = LIVE.MeshCoreNotifier(
            {"meshcore": {"enabled": True, "classes": ["person"]}}
        )
        for index in range(meshcore._q.maxsize):
            meshcore._q.put_nowait(f"queued-{index}")

        with self.assertLogs("bipod", level="WARNING"):
            meshcore.notify("driveway", "person", 7)

        self.assertNotIn("driveway", meshcore._last_sent)
        meshcore._q.get_nowait()
        meshcore.notify("driveway", "person", 7)
        queued = [meshcore._q.get_nowait() for _ in range(meshcore._q.qsize())]
        self.assertTrue(any("(#7)" in message for message in queued))

    def test_enabled_notifier_rejects_unsupported_transport(self):
        with self.assertRaisesRegex(ValueError, "meshcore.transport"):
            LIVE.MeshCoreNotifier(
                {"meshcore": {"enabled": True, "transport": "bluetooth"}}
            )

    def test_tcp_transport_requires_host_and_valid_port(self):
        with self.assertRaisesRegex(ValueError, "meshcore.port"):
            LIVE.MeshCoreNotifier(
                {"meshcore": {"enabled": True, "transport": "tcp"}}
            )
        with self.assertRaisesRegex(ValueError, "meshcore.tcp_port"):
            LIVE.MeshCoreNotifier(
                {
                    "meshcore": {
                        "enabled": True,
                        "transport": "tcp",
                        "port": "localhost",
                        "tcp_port": 70000,
                    }
                }
            )


if __name__ == "__main__":
    unittest.main()
