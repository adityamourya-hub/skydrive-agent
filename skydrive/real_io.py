"""Drop-in real-world adapters with the same interfaces as the simulators.

NOT exercised by the benchmark (the sandbox it ran in has no display, microphone
or API key). They show where the real pieces plug in:

  ScreenSource      -> replaces Desktop.run()       : frames into agent.on_frame
  OSExecutor        -> replaces Desktop.click()     : the agent's actuator
  OpenAIStreamModel -> replaces SimVLM.stream()     : any streaming multimodal API

Deps: pip install mss pyautogui openai httpx[http2]
Remote agent? Put the screen + mic on a WebRTC peer (aiortc) and run these loops
server-side; the agent code does not change, only where frames/audio come from.
"""
from __future__ import annotations

import asyncio
import base64

import cv2
import numpy as np

from .core import Frame, now


class ScreenSource:
    """Captures the primary monitor at `fps` and pushes grayscale frames to subscribers."""

    def __init__(self, fps: int = 30, scale: float = 0.5):
        import mss
        self.sct, self.fps, self.scale = mss.mss(), fps, scale
        self.subscribers: list = []
        self.version = 0

    async def run(self) -> None:
        mon = self.sct.monitors[1]
        period, nxt = 1 / self.fps, now()
        while True:
            raw = np.asarray(self.sct.grab(mon))[:, :, :3]
            img = cv2.cvtColor(cv2.resize(raw, None, fx=self.scale, fy=self.scale), cv2.COLOR_BGR2GRAY)
            self.version += 1
            fr = Frame(self.version, now(), img, {"scale": self.scale})
            for s in self.subscribers:
                s(fr)
            nxt += period
            await asyncio.sleep(max(0, nxt - now()))


class OSExecutor:
    def __init__(self, scale: float = 0.5):
        import pyautogui
        pyautogui.PAUSE = 0
        self.gui, self.scale = pyautogui, scale

    def click(self, x: float, y: float):
        self.gui.click(x / self.scale, y / self.scale)


SYSTEM_PROMPT = (  # keep this byte-identical across calls so the provider's prompt cache hits
    "You operate a computer. You see the latest screenshot and the user's (possibly partial) spoken "
    "instruction. Reply ONLY with JSON objects, one per line, no prose:\n"
    '{"op":"click","x":<px>,"y":<px>,"target":"<what>"} | {"op":"type","text":"..."} | {"op":"wait"}\n'
    "Coordinates are in the screenshot's pixel space. If the instruction is incomplete, reply {\"op\":\"wait\"}."
)


class OpenAIStreamModel:
    """Persistent HTTP/2 client + stable prefix (prompt caching) + streamed, action-only output."""

    def __init__(self, model: str = "gpt-4.1-mini"):
        import httpx
        import openai
        self.model = model
        self.client = openai.AsyncOpenAI(http_client=httpx.AsyncClient(
            http2=True, timeout=30, limits=httpx.Limits(max_keepalive_connections=4, keepalive_expiry=600)))
        self.stats = dict(requests=0)

    async def connect(self) -> None:          # pay TCP+TLS once, before the user speaks
        await self.client.models.retrieve(self.model)

    async def stream(self, frame: Frame, intent_text: str, standing: str | None, **_):
        self.stats["requests"] += 1
        ok, jpg = cv2.imencode(".jpg", frame.img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        b64 = base64.b64encode(jpg.tobytes()).decode()
        user = [{"type": "text", "text": f"Standing instruction: {standing or 'none'}\nUser said: {intent_text!r}"},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}]
        resp = await self.client.chat.completions.create(
            model=self.model, stream=True, temperature=0, max_tokens=120,
            messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}])
        async for ev in resp:
            if ev.choices and ev.choices[0].delta.content:
                yield ev.choices[0].delta.content
