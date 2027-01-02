"""Meshtastic and MeshCore alert notifiers for Bipod Live."""
from __future__ import annotations

import asyncio
import logging
import queue
import threading
import time
from typing import Any, Protocol

LOG = logging.getLogger("bipod")


class MeshtasticNotifier:
    """Background Meshtastic alert sender with per-camera toggles, class filters, and per-cam+class cooldowns."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.root_cfg = cfg if isinstance(cfg, dict) else {}
        tcfg = self.root_cfg.get("meshtastic", {}) if isinstance(self.root_cfg.get("meshtastic"), dict) else {}
        self.tcfg = tcfg
        self.cams_cfg = self.root_cfg.get("cameras", {}) if isinstance(self.root_cfg.get("cameras"), dict) else {}
        self.enabled = bool(tcfg.get("enabled", False))
        self.transport = str(tcfg.get("transport") or "serial").strip().lower()
        self.port = str(tcfg.get("port") or "").strip() or None
        self.host = str(tcfg.get("host") or "").strip() or None
        self.tcp_port = int(tcfg.get("tcp_port", 4403))
        self.channel_index = int(tcfg.get("channel_index", 0))
        self.default_classes = [str(c).lower() for c in (tcfg.get("classes") or ["person"])]
        self.default_cooldown = max(1.0, float(tcfg.get("cooldown_seconds", 60.0)))
        self.prefix = str(tcfg.get("prefix", "Bipod")).strip() or "Bipod"
        self._last_sent: dict[tuple[str, str], float] = {}
        self._q: queue.Queue[str] = queue.Queue(maxsize=16)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _cam_cfg(self, camera: str) -> dict[str, Any]:
        c = self.cams_cfg.get(camera, {})
        return c if isinstance(c, dict) else {}

    def start(self) -> None:
        if not self.enabled or self._thread is not None:
            return
        self._thread = threading.Thread(target=self._worker, name="meshtastic-tx", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)

    def notify(self, camera: str, class_name: str, track_id: int) -> None:
        if not self.enabled:
            return
        cam_cfg = self._cam_cfg(camera)
        if not _mesh_allow_and_cooldown(
            notifier_cfg=self.tcfg,
            cam_cfg=cam_cfg,
            cam_toggle_key="meshtastic",
            cam_classes_key="meshtastic_classes",
            cam_blocked_key="meshtastic_blocked_classes",
            default_classes=self.default_classes,
            default_cooldown=self.default_cooldown,
            last_sent=self._last_sent,
            camera=camera,
            class_name=class_name,
            now=time.monotonic(),
        ):
            return
        msg = f"{self.prefix}: {class_name} on {camera} (#{track_id}) @ {time.strftime('%H:%M:%S')}"
        try:
            self._q.put_nowait(msg)
        except queue.Full:
            pass

    def _worker(self) -> None:
        use_tcp = self.transport == "tcp"
        try:
            import meshtastic
            if use_tcp:
                import meshtastic.tcp_interface
            else:
                import meshtastic.serial_interface
        except ImportError:
            LOG.warning("meshtastic.enabled is true, but meshtastic package is not installed")
            return

        iface = None
        while not self._stop.is_set():
            try:
                msg = self._q.get(timeout=0.2)
            except queue.Empty:
                continue

            for attempt in range(2):
                try:
                    if iface is None:
                        if use_tcp:
                            host = self.host or self.port or "127.0.0.1"
                            LOG.info("Connecting to Meshtastic node (tcp=%s:%d)", host, self.tcp_port)
                            iface = meshtastic.tcp_interface.TCPInterface(
                                hostname=host,
                                portNumber=self.tcp_port,
                            )
                        else:
                            LOG.info("Connecting to Meshtastic node (port=%s)", self.port or "auto")
                            iface = (
                                meshtastic.serial_interface.SerialInterface(self.port)
                                if self.port
                                else meshtastic.serial_interface.SerialInterface()
                            )
                    iface.sendText(msg, channelIndex=self.channel_index)
                    LOG.info("Meshtastic alert sent: %s", msg)
                    break
                except Exception as exc:
                    LOG.warning("Meshtastic send failed (attempt %d): %s", attempt + 1, exc)
                    if iface is not None:
                        try:
                            iface.close()
                        except Exception:
                            pass
                        iface = None
                    time.sleep(2.0)

        if iface is not None:
            try:
                iface.close()
            except Exception:
                pass


class MeshCoreNotifier:
    """Asynchronous MeshCore alert sender running on a dedicated worker thread."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        mcfg = cfg.get("meshcore", {}) if isinstance(cfg, dict) else {}
        self.enabled = bool(mcfg.get("enabled", False))
        self.transport = str(mcfg.get("transport", "serial")).strip().lower() or "serial"
        self.port = str(mcfg.get("port") or "").strip() or None
        self.tcp_port = int(mcfg.get("tcp_port", 5000))
        self.channel_index = int(mcfg.get("channel_index", 0))
        self.recipient = str(mcfg.get("recipient") or "").strip() or None
        self.classes = {
            str(c).strip().lower()
            for c in (mcfg.get("classes") or ["person"])
            if str(c).strip()
        }
        self.cooldown = max(5.0, float(mcfg.get("cooldown_seconds", 60.0)))
        self.prefix = str(mcfg.get("prefix", "Bipod")).strip() or "Bipod"
        if self.enabled:
            if self.transport not in {"serial", "ble", "tcp"}:
                raise ValueError("meshcore.transport must be one of: serial, ble, tcp")
            if self.transport in {"ble", "tcp"} and not self.port:
                raise ValueError(f"meshcore.port is required when transport is {self.transport!r}")
            if self.transport == "tcp" and not 1 <= self.tcp_port <= 65535:
                raise ValueError("meshcore.tcp_port must be between 1 and 65535")
            if self.recipient is None and self.channel_index < 0:
                raise ValueError("meshcore.channel_index must be >= 0")
        self._last_sent: dict[str, float] = {}
        self._q: queue.Queue[str] = queue.Queue(maxsize=16)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if not self.enabled or self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run_loop, name="meshcore-tx", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)

    def notify(self, camera: str, class_name: str, track_id: int) -> None:
        if not self.enabled:
            return
        normalized_class = str(class_name or "").strip().lower()
        if not normalized_class or (self.classes and normalized_class not in self.classes):
            return
        now = time.monotonic()
        if now - self._last_sent.get(camera, 0.0) < self.cooldown:
            return
        msg = f"{self.prefix}: {normalized_class} on {camera} (#{track_id}) @ {time.strftime('%H:%M:%S')}"
        try:
            self._q.put_nowait(msg)
        except queue.Full:
            LOG.warning("MeshCore notification queue is full; dropping alert for %s on %s", normalized_class, camera)
            return
        self._last_sent[camera] = now

    def _run_loop(self) -> None:
        try:
            from meshcore import MeshCore
        except ImportError:
            LOG.warning("meshcore.enabled is true, but meshcore package is not installed")
            return

        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._worker(MeshCore))
        finally:
            loop.close()

    async def _connect(self, mc_cls: Any) -> Any:
        if self.transport == "ble":
            if not self.port:
                raise ValueError("meshcore.port (BLE address) is required when transport='ble'")
            return await mc_cls.create_ble(self.port)
        if self.transport == "tcp":
            if not self.port:
                raise ValueError("meshcore.port (host) is required when transport='tcp'")
            return await mc_cls.create_tcp(self.port, self.tcp_port)
        return await mc_cls.create_serial(self.port)

    async def _send_one(self, mc: Any, msg: str) -> None:
        if self.recipient:
            contact = mc.get_contact_by_name(self.recipient)
            target = contact if contact is not None else self.recipient
            await mc.commands.send_msg(target, msg)
        else:
            await mc.commands.send_chan_msg(self.channel_index, msg)

    async def _worker(self, mc_cls: Any) -> None:
        mc = None
        while not self._stop.is_set():
            try:
                msg = self._q.get_nowait()
            except queue.Empty:
                await asyncio.sleep(0.2)
                continue

            for attempt in range(2):
                try:
                    if mc is None:
                        LOG.info("Connecting to MeshCore node (transport=%s port=%s)", self.transport, self.port or "auto")
                        mc = await self._connect(mc_cls)
                    await self._send_one(mc, msg)
                    LOG.info("MeshCore alert sent: %s", msg)
                    break
                except Exception as exc:
                    LOG.warning("MeshCore send failed (attempt %d): %s", attempt + 1, exc)
                    if mc is not None:
                        try:
                            await mc.disconnect()
                        except Exception:
                            pass
                        mc = None
                    await asyncio.sleep(2.0)

        if mc is not None:
            try:
                await mc.disconnect()
            except Exception:
                pass


class TrackNotifier(Protocol):
    def notify(self, camera: str, class_name: str, track_id: int) -> None: ...


class CompositeNotifier:
    def __init__(self, *notifiers: TrackNotifier) -> None:
        self.notifiers = notifiers

    def notify(self, camera: str, class_name: str, track_id: int) -> None:
        for notifier in self.notifiers:
            notifier.notify(camera, class_name, track_id)


def _mesh_allow_and_cooldown(
    notifier_cfg: dict[str, Any],
    cam_cfg: dict[str, Any],
    cam_toggle_key: str,
    cam_classes_key: str,
    cam_blocked_key: str,
    default_classes: list[str],
    default_cooldown: float,
    last_sent: dict[tuple[str, str], float],
    camera: str,
    class_name: str,
    now: float,
) -> bool:
    """Return True if an alert for (camera, class_name) should be enqueued."""
    if not bool(notifier_cfg.get("enabled", False)):
        return False

    if cam_toggle_key in cam_cfg and cam_cfg.get(cam_toggle_key) is not None:
        if not bool(cam_cfg.get(cam_toggle_key)):
            return False

    cls_norm = str(class_name or "").strip().lower()
    if not cls_norm:
        return False

    raw_allowed = (
        cam_cfg.get(cam_classes_key)
        if cam_cfg.get(cam_classes_key) is not None
        else notifier_cfg.get("classes", default_classes)
    )
    allowed = {str(c).strip().lower() for c in (raw_allowed or []) if str(c).strip()}
    if allowed and cls_norm not in allowed:
        return False

    raw_blocked = (
        cam_cfg.get(cam_blocked_key)
        if cam_cfg.get(cam_blocked_key) is not None
        else notifier_cfg.get("blocked_classes", [])
    )
    blocked = {str(c).strip().lower() for c in (raw_blocked or []) if str(c).strip()}
    if cls_norm in blocked:
        return False

    cooldown = max(
        1.0,
        float(
            cam_cfg.get(
                f"{cam_toggle_key}_cooldown_seconds",
                notifier_cfg.get("cooldown_seconds", default_cooldown),
            )
        ),
    )
    key = (str(camera), cls_norm)
    if now - last_sent.get(key, 0.0) < cooldown:
        return False

    last_sent[key] = now
    return True
