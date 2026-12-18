"""Model-agnostic building blocks of the concurrent agent.

* LatestSlot     - back-pressure: the screen produces 30 FPS, the model eats ~2;
                   keep only the newest frame and count what was dropped.
* parse_intent   - cheap local parse of a (partial) transcript. Used to decide
                   *when* an utterance is actionable and when it changed meaning.
* IntentTracker  - versioned intent. Every change of meaning bumps an epoch;
                   anything produced for an older epoch is stale.
* CommandParser  - incremental parser that pulls complete JSON commands out of a
                   token stream, so the first command can run before the rest
                   has been generated.
* Grounder       - late-binding of coordinates: an action carries the patch the
                   model looked at; just before clicking we re-find that patch
                   in the *current* frame (or drop the action if it is gone).
"""
from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np


def now() -> float:
    return time.perf_counter()


COLORS = ["red", "blue", "green", "yellow", "purple", "orange"]
CORRECTIONS = {"no", "wait", "actually", "instead", "sorry"}
YES_WORDS = {"yes", "yeah", "yep", "confirm", "confirmed", "sure", "ok", "okay", "go"}
NO_WORDS = {"no", "nope", "cancel", "dont", "don", "abort", "stop"}
STOP_WORDS = {"stop", "halt", "freeze"}
OVERLAY_RECT = (640 - 250, 6, 244, 52)   # the agent's floating status panel with a live mic waveform (x, y, w, h)


@dataclass
class Frame:
    version: int
    t: float
    img: np.ndarray            # grayscale uint8 screen
    layout: dict = field(repr=False, default_factory=dict)  # ground truth, ONLY the simulated model may read it


@dataclass
class Action:
    cmd: dict
    epoch: int | None          # None = produced by a standing instruction (no voice epoch)
    frame: Frame               # the frame the model looked at
    t_created: float


# --------------------------------------------------------------------------- frames
class LatestSlot:
    """Single-slot mailbox. put() overwrites; anything never read counts as dropped."""

    def __init__(self) -> None:
        self.item: Any = None
        self.version = 0
        self._read_version = 0
        self.dropped = 0

    def put(self, item: Any) -> None:
        if self.item is not None and self._read_version < self.version:
            self.dropped += 1
        self.item = item
        self.version += 1

    def get(self) -> Any:
        self._read_version = self.version
        return self.item

    def peek(self) -> Any:
        return self.item


def thumb(img: np.ndarray) -> np.ndarray:
    return cv2.resize(img, (80, 45), interpolation=cv2.INTER_AREA)


def visually_changed(a: np.ndarray, b: np.ndarray, px_thr: int = 12, frac: float = 0.01) -> bool:
    """Cheap change gate on 80x45 thumbnails (~10 us). True if >1% of pixels moved noticeably."""
    d = cv2.absdiff(a, b)
    return float(np.count_nonzero(d > px_thr)) / d.size > frac


# --------------------------------------------------------------------------- intent
def parse_intent(text: str) -> tuple[str, ...]:
    """Ordered targets the user currently wants. A correction word discards what came before it."""
    words = re.findall(r"[a-z]+", text.lower())
    last = -1
    for i, w in enumerate(words):
        if w in CORRECTIONS:
            last = i
    return tuple(w for w in words[last + 1:] if w in COLORS)


class IntentTracker:
    def __init__(self) -> None:
        self.text = ""
        self.targets: tuple[str, ...] = ()
        self.epoch = 0
        self.committed_epoch = -1
        self.final = False
        self._ev = asyncio.Event()

    def _notify(self) -> None:
        self._ev.set()
        self._ev = asyncio.Event()

    async def wait_change(self) -> None:
        await self._ev.wait()

    def update(self, text: str) -> bool:
        """Returns True if the *meaning* changed (new epoch)."""
        self.text = text
        t = parse_intent(text)
        if t == self.targets:
            return False
        self.targets = t
        self.epoch += 1
        self.final = False
        self._notify()
        return True

    def commit(self) -> None:
        self.committed_epoch = self.epoch
        self._notify()


# --------------------------------------------------------------------------- commands
class CommandParser:
    """Feed arbitrary text chunks; get back every JSON object as soon as its closing brace arrives.
    Free text between objects (e.g. 'Thought: ...') is skipped."""

    def __init__(self) -> None:
        self.buf = ""

    def feed(self, chunk: str) -> list[dict]:
        self.buf += chunk
        out: list[dict] = []
        while True:
            s = self.buf.find("{")
            if s < 0:
                self.buf = ""
                return out
            depth, end, in_str, esc = 0, -1, False, False
            for i in range(s, len(self.buf)):
                c = self.buf[i]
                if in_str:
                    if esc:
                        esc = False
                    elif c == "\\":
                        esc = True
                    elif c == '"':
                        in_str = False
                elif c == '"':
                    in_str = True
                elif c == "{":
                    depth += 1
                elif c == "}":
                    depth -= 1
                    if depth == 0:
                        end = i
                        break
            if end < 0:
                self.buf = self.buf[s:]
                return out
            try:
                out.append(json.loads(self.buf[s:end + 1]))
            except json.JSONDecodeError:
                pass
            self.buf = self.buf[end + 1:]


# --------------------------------------------------------------------------- grounding
class Grounder:
    """Late-binding of click coordinates against the newest frame."""

    def __init__(self, pw: int = 80, ph: int = 34, same: float = 0.90, match: float = 0.80, radius: int = 260):
        self.pw, self.ph, self.same, self.match, self.radius = pw, ph, same, match, radius

    def resolve(self, src: np.ndarray, x: int, y: int, cur: np.ndarray):
        r = self._resolve(src, x, y, cur, self.pw, self.ph, self.match)
        if r is None:   # source patch may include an overlapping element: retry on a tighter core patch
            r = self._resolve(src, x, y, cur, self.pw // 2, self.ph // 2 + 2, 0.85)
        return r

    def _resolve(self, src, x, y, cur, pw, ph, thr):
        H, W = src.shape[:2]
        x0 = int(min(max(0, x - pw // 2), W - pw))
        y0 = int(min(max(0, y - ph // 2), H - ph))
        tpl = src[y0:y0 + ph, x0:x0 + pw]
        if tpl.std() < 3:                       # nothing distinctive to track
            return x, y, "flat"
        here = cur[y0:y0 + ph, x0:x0 + pw]
        s = float(np.nan_to_num(cv2.matchTemplate(here, tpl, cv2.TM_CCOEFF_NORMED)[0, 0]))
        if s >= self.same:
            return x, y, "same"
        r = self.radius
        sx0, sy0 = max(0, x0 - r), max(0, y0 - r)
        sx1, sy1 = min(W, x0 + pw + r), min(H, y0 + ph + r)
        res = np.nan_to_num(cv2.matchTemplate(cur[sy0:sy1, sx0:sx1], tpl, cv2.TM_CCOEFF_NORMED))
        _, mv, _, ml = cv2.minMaxLoc(res)
        if mv >= thr:
            return sx0 + ml[0] + (x - x0), sy0 + ml[1] + (y - y0), "relocated"
        return None                             # target gone/occluded -> drop and re-infer
