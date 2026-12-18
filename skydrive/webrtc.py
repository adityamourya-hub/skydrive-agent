"""WebRTC transport between the user's machine and the agent.

    user side                                  agent side
    ---------                                  ----------
    Desktop frames ──► ScreenTrack (VP8) ═══►  decode ─► agent.on_frame
    STT events     ──► "voice" datachannel ═►  agent.on_speech
    desktop.click  ◄── "actions" datachannel ◄ agent executor (ClickProxy)

Both peers run in one process over loopback UDP, so the numbers include the
real cost of VP8 encode -> RTP packetisation -> jitter buffer -> decode, but
not an internet hop (add your RTT on top).

Every frame carries an 8-px barcode strip with its version number. The agent
reads it back after decoding to get the capture timestamp (glass-to-agent
latency). The simulated model also uses it to look up the ground-truth
layout; a real model would just look at the pixels.
"""
from __future__ import annotations

import asyncio
import fractions
import json
from collections import OrderedDict

import cv2
import numpy as np
from aiortc import MediaStreamTrack, RTCConfiguration, RTCPeerConnection
from aiortc.codecs import vpx

from .core import Frame, now
from .sim_speech import SpeechEvent

# Screen content (text, thin edges) needs more bits than webcam video does.
vpx.DEFAULT_BITRATE = 2_500_000
vpx.MIN_BITRATE = 1_000_000
vpx.MAX_BITRATE = 4_000_000

STRIP, CELL, BITS = 8, 8, 24


def _stamp(canvas: np.ndarray, n: int) -> None:
    for b in range(BITS):
        canvas[0:STRIP, b * CELL:(b + 1) * CELL] = 255 if (n >> b) & 1 else 0


def _read_stamp(img: np.ndarray) -> int:
    n = 0
    for b in range(BITS):
        if img[1:STRIP - 1, b * CELL + 2:(b + 1) * CELL - 2].mean() > 127:
            n |= 1 << b
    return n


class ScreenTrack(MediaStreamTrack):
    """Video track that always sends the newest desktop frame (stale frames are skipped, never queued)."""
    kind = "video"

    def __init__(self) -> None:
        super().__init__()
        self._latest: Frame | None = None
        self._ev = asyncio.Event()
        self.sent = 0

    def push(self, fr: Frame) -> None:
        self._latest = fr
        self._ev.set()

    async def recv(self):
        import av
        await self._ev.wait()
        self._ev.clear()
        fr = self._latest
        h, w = fr.img.shape
        canvas = np.zeros((h + STRIP, w), np.uint8)
        canvas[STRIP:] = fr.img
        _stamp(canvas, fr.version)
        vf = av.VideoFrame.from_ndarray(cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR), format="bgr24")
        vf.pts = fr.version * 3000
        vf.time_base = fractions.Fraction(1, 90000)
        self.sent += 1
        return vf


class ClickProxy:
    """Stands in for the desktop on the agent side: clicks travel back over the 'actions' channel."""

    def __init__(self, link: "WebRTCLink") -> None:
        self.link = link

    def click(self, x: float, y: float) -> None:
        self.link.agent_actions.send(json.dumps({"x": float(x), "y": float(y), "t": now()}))


class WebRTCLink:
    def __init__(self, desktop) -> None:
        self.desktop = desktop
        self.track = ScreenTrack()
        self.registry: OrderedDict[int, tuple[float, dict]] = OrderedDict()   # version -> (t_capture, layout)
        self.lat = {"frame": [], "voice": [], "action": []}
        self.frames_rx = 0
        self.bad_stamps = 0
        self._tasks: list[asyncio.Task] = []
        self._first_frame = asyncio.Event()
        self._agent_voice_open = asyncio.Event()
        self.agent_actions = None

    # user side: called by the desktop at 30 FPS
    def on_desktop_frame(self, fr: Frame) -> None:
        self.registry[fr.version] = (fr.t, fr.layout)
        while len(self.registry) > 600:
            self.registry.popitem(last=False)
        self.track.push(fr)

    # user side: called by the speech recogniser
    def send_speech(self, ev: SpeechEvent) -> None:
        self.voice.send(json.dumps({"kind": ev.kind, "text": ev.text, "t": ev.t}))

    async def connect(self, agent) -> None:
        cfg = RTCConfiguration(iceServers=[])
        self.pc_user, self.pc_agent = RTCPeerConnection(cfg), RTCPeerConnection(cfg)
        self.pc_user.addTrack(self.track)
        self.voice = self.pc_user.createDataChannel("voice", ordered=True)
        user_actions = self.pc_user.createDataChannel("actions", ordered=True)

        @user_actions.on("message")
        def _on_action(msg):
            m = json.loads(msg)
            self.lat["action"].append(now() - m["t"])
            self.desktop.click(m["x"], m["y"])

        @self.pc_agent.on("track")
        def _on_track(track):
            self._tasks.append(asyncio.create_task(self._consume(track, agent)))

        @self.pc_agent.on("datachannel")
        def _on_dc(ch):
            if ch.label == "voice":
                @ch.on("message")
                def _on_voice(msg):
                    m = json.loads(msg)
                    self.lat["voice"].append(now() - m["t"])
                    agent.on_speech(SpeechEvent(m["kind"], m["text"], now()))
                self._agent_voice_open.set()
            elif ch.label == "actions":
                self.agent_actions = ch

        await self.pc_user.setLocalDescription(await self.pc_user.createOffer())
        await self.pc_agent.setRemoteDescription(self.pc_user.localDescription)
        await self.pc_agent.setLocalDescription(await self.pc_agent.createAnswer())
        await self.pc_user.setRemoteDescription(self.pc_agent.localDescription)
        await asyncio.wait_for(self._first_frame.wait(), 15)
        await asyncio.wait_for(self._agent_voice_open.wait(), 15)
        while self.agent_actions is None or self.agent_actions.readyState != "open":
            await asyncio.sleep(0.01)
        for k in self.lat:
            self.lat[k].clear()          # don't count connection set-up

    async def _consume(self, track, agent) -> None:
        while True:
            try:
                vf = await track.recv()
            except Exception:
                return
            img = vf.to_ndarray(format="gray")
            v = _read_stamp(img[:STRIP])
            meta = self.registry.get(v)
            if meta is None:
                self.bad_stamps += 1
                continue
            t_cap, layout = meta
            self.frames_rx += 1
            self.lat["frame"].append(now() - t_cap)
            agent.on_frame(Frame(v, t_cap, np.ascontiguousarray(img[STRIP:]), layout))
            self._first_frame.set()

    async def close(self) -> None:
        for t in self._tasks:
            t.cancel()
        await self.pc_user.close()
        await self.pc_agent.close()
