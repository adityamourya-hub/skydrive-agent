"""A rendered 30 FPS 'desktop' with buttons, optional motion (drift + scroll jumps) and popups.

Hit-testing uses the *true current* positions, so a click computed from an old
frame misses if the UI moved in the meantime - exactly the race we care about.
"""
from __future__ import annotations

import asyncio
import random
from dataclasses import dataclass

import cv2
import numpy as np

from .core import COLORS, OVERLAY_RECT, Frame, now

W, H = 640, 360
BW, BH = 96, 40
PW, PH = 220, 110
OKW, OKH = 70, 30


def _sprite(label: str, idx: int) -> np.ndarray:
    """Each button gets its own high-contrast texture (angle + frequency) and a label - like real UI icons."""
    yy, xx = np.mgrid[0:BH, 0:BW]
    ang = idx * np.pi / len(COLORS) + 0.2
    freq = 0.25 + 0.09 * idx
    tex = np.sin((xx * np.cos(ang) + yy * np.sin(ang)) * freq) * np.cos(yy * 0.15 * (idx % 3 + 1))
    img = np.clip(128 + 110 * tex, 0, 255).astype(np.uint8)
    cv2.rectangle(img, (0, 0), (BW - 1, BH - 1), 255, 2)
    cv2.rectangle(img, (4, 4), (60, 20), 20, -1)
    cv2.putText(img, label.upper()[:6], (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.4, 255, 1, cv2.LINE_AA)
    return img


def _popup() -> np.ndarray:
    img = np.full((PH, PW), 225, np.uint8)
    cv2.rectangle(img, (0, 0), (PW - 1, PH - 1), 40, 2)
    cv2.rectangle(img, (0, 0), (PW - 1, 24), 90, -1)
    cv2.putText(img, "ALERT", (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 255, 1, cv2.LINE_AA)
    cv2.putText(img, "Session expiring", (12, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.45, 30, 1, cv2.LINE_AA)
    ok = np.full((OKH, OKW), 70, np.uint8)
    cv2.rectangle(ok, (0, 0), (OKW - 1, OKH - 1), 0, 2)
    cv2.putText(ok, "OK", (24, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, 255, 1, cv2.LINE_AA)
    img[PH - OKH - 10:PH - 10, PW - OKW - 10:PW - 10] = ok
    return img


def _background() -> np.ndarray:
    g = np.tile(np.linspace(150, 185, W, dtype=np.float32), (H, 1)).astype(np.uint8)
    g[::24, :] = 140
    g[:, ::24] = 140
    return g


@dataclass
class El:
    id: str
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0


class Desktop:
    def __init__(self, seed: int = 0, motion: str = "static", fps: int = 30,
                 capture_excludes_overlay: bool = False):
        """capture_excludes_overlay models the OS feature that hides a window from screen capture
        (macOS NSWindow.sharingType = .none, Windows SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE)):
        the user still sees the agent's HUD, but captured frames never contain it."""
        self.rng = random.Random(seed)
        self.overlay_text: str | None = None
        self.overlay_phase = 0
        self.pressed: dict[str, float] = {}     # buttons show a pressed state for a moment after a click
        self.capture_excludes_overlay = capture_excludes_overlay
        self.motion, self.fps = motion, fps
        self.sprites = {c: _sprite(c, i) for i, c in enumerate(COLORS)}
        self.popup_img = _popup()
        self.bg = _background()
        self.els: dict[str, El] = {}
        self.popup: dict | None = None
        self.popup_log: list[dict] = []
        self.clicks: list[tuple[float, int, int, str | None]] = []
        self.subscribers: list = []
        self.version = 0
        self._next_scroll = 0.0
        self.reshuffle()

    # ---------------------------------------------------------------- state
    def reshuffle(self) -> None:
        cells = [(cx, cy) for cx in range(4) for cy in range(3)]
        self.rng.shuffle(cells)
        self.els = {}
        for c, (cx, cy) in zip(COLORS, cells):
            x = 30 + cx * 150 + self.rng.uniform(0, 20)
            y = 30 + cy * 110 + self.rng.uniform(0, 30)
            vx = vy = 0.0
            if self.motion == "moving":
                vx = self.rng.choice([-1, 1]) * self.rng.uniform(80, 160)
                vy = self.rng.choice([-1, 1]) * self.rng.uniform(40, 90)
            self.els[c] = El(c, x, y, vx, vy)
        self._next_scroll = now() + self.rng.uniform(0.5, 1.0)

    def _step(self, dt: float) -> None:
        if self.motion != "moving":
            return
        for e in self.els.values():
            e.x += e.vx * dt
            e.y += e.vy * dt
            if not 5 <= e.x <= W - BW - 5:
                e.vx = -e.vx
                e.x = min(max(e.x, 5), W - BW - 5)
            if not 5 <= e.y <= H - BH - 5:
                e.vy = -e.vy
                e.y = min(max(e.y, 5), H - BH - 5)
        if now() >= self._next_scroll:          # content "scroll" jump
            dy = self.rng.choice([-1, 1]) * self.rng.uniform(30, 60)
            lo, hi = 5, H - BH - 5
            for e in self.els.values():          # reflect at the edges instead of stacking buttons there
                y = e.y + dy
                e.y = 2 * lo - y if y < lo else (2 * hi - y if y > hi else y)
            self._next_scroll = now() + self.rng.uniform(0.5, 1.0)

    def layout(self) -> dict:
        lay = {"buttons": {e.id: (int(e.x + BW / 2), int(e.y + BH / 2)) for e in self.els.values()}, "popup": None}
        if self.popup:
            p = self.popup
            lay["popup"] = (int(p["x"] + PW - OKW / 2 - 10), int(p["y"] + PH - OKH / 2 - 10))
        return lay

    def set_overlay(self, text: str | None, phase: int = 0) -> None:
        """Called by the agent: its on-screen HUD (click-through, always on top) - a status line plus
        a live microphone waveform, like the floating panels real voice agents show."""
        self.overlay_text = text
        self.overlay_phase = phase

    def render(self, include_overlay: bool = True) -> np.ndarray:
        img = self.bg.copy()
        for e in self.els.values():
            x, y = int(e.x), int(e.y)
            sp = self.sprites[e.id]
            if now() - self.pressed.get(e.id, -1e9) < 0.35:
                sp = 255 - sp                       # pressed: inverted, like a real button's active state
            img[y:y + BH, x:x + BW] = sp
        if self.popup:
            x, y = self.popup["x"], self.popup["y"]
            img[y:y + PH, x:x + PW] = self.popup_img
        if include_overlay and self.overlay_text:
            ox, oy, ow, oh = OVERLAY_RECT
            cv2.rectangle(img, (ox, oy), (ox + ow - 1, oy + oh - 1), 25, -1)
            cv2.putText(img, self.overlay_text[:34], (ox + 8, oy + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, 255, 1,
                        cv2.LINE_AA)
            ph = self.overlay_phase
            for i in range(28):                                   # waveform bars
                hgt = int(4 + 24 * (0.5 + 0.5 * np.sin(ph * 0.9 + i * 0.7) * np.cos(ph * 0.37 + i * 0.21)))
                x = ox + 8 + i * 8
                cv2.rectangle(img, (x, oy + oh - 6 - hgt), (x + 4, oy + oh - 6), 210, -1)
        return img

    # ---------------------------------------------------------------- actions
    def spawn_popup(self) -> None:
        x = self.rng.randint(20, W - PW - 20)
        y = self.rng.randint(20, H - PH - 20)
        self.popup = {"x": x, "y": y, "t_spawn": now(), "t_visible": None, "t_closed": None}
        self.popup_log.append(self.popup)

    def click(self, x: float, y: float) -> str | None:
        t, hit = now(), None
        p = self.popup
        if p:
            okx0, oky0 = p["x"] + PW - OKW - 10, p["y"] + PH - OKH - 10
            if okx0 <= x < okx0 + OKW and oky0 <= y < oky0 + OKH:
                hit = "popup_ok"
                p["t_closed"] = t
                self.popup = None
            elif p["x"] <= x < p["x"] + PW and p["y"] <= y < p["y"] + PH:
                hit = "popup_body"
        if hit is None:
            for e in self.els.values():
                if e.x <= x < e.x + BW and e.y <= y < e.y + BH:
                    hit = e.id
        if hit in self.els:
            self.pressed[hit] = t
        self.clicks.append((t, int(x), int(y), hit))
        return hit

    # ---------------------------------------------------------------- loop
    async def run(self) -> None:
        period = 1.0 / self.fps
        nxt = last = now()
        while True:
            t = now()
            self._step(t - last)
            last = t
            img = self.render(include_overlay=not self.capture_excludes_overlay)   # what screen capture sees
            self.version += 1
            if self.popup and self.popup["t_visible"] is None:
                self.popup["t_visible"] = t
            fr = Frame(self.version, t, img, self.layout())
            for s in self.subscribers:
                s(fr)
            nxt += period
            await asyncio.sleep(max(0.0, nxt - now()))
