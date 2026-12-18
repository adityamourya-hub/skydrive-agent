"""Streaming speech-to-text simulator.

Emits, in real time:
  partial  - running transcript, `stt_lag` after each word is spoken
  commit   - VAD saw `vad_gap` of silence (fast, ~250 ms)
  final    - STT endpointing finished (slow, ~800 ms) - what a traditional agent waits for
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass

from .config import SpeechProfile
from .core import now


@dataclass
class SpeechEvent:
    kind: str
    text: str
    t: float


async def speak(words: list[str], sinks: list, prof: SpeechProfile = SpeechProfile(),
                pauses: dict[int, float] | None = None) -> float:
    """Speak `words`; returns the wall-clock time the user stopped speaking."""
    pauses = pauses or {}
    t0 = now()
    t = t0
    ev: list[tuple[float, str, str]] = []
    spoken: list[str] = []
    for i, w in enumerate(words):
        t += prof.word_dur
        spoken.append(w)
        ev.append((t + prof.stt_lag, "partial", " ".join(spoken)))
        gap = pauses.get(i, 0.0)
        if i < len(words) - 1 and gap >= prof.vad_gap:
            ev.append((t + prof.vad_gap, "commit", " ".join(spoken)))
        if i < len(words) - 1:
            t += gap
    speech_end = t
    full = " ".join(words)
    ev.append((speech_end + prof.vad_gap, "commit", full))
    ev.append((speech_end + prof.endpoint + prof.final_proc, "final", full))
    ev.sort(key=lambda e: e[0])
    for at, kind, text in ev:
        await asyncio.sleep(max(0.0, at - now()))
        e = SpeechEvent(kind, text, now())
        for s in sinks:
            s(e)
    return speech_end
