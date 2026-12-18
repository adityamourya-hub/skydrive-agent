"""Latency-faithful stand-in for a hosted multimodal model.

Perception is an oracle (it reads the ground-truth layout *of the frame it was
given*, so its coordinates go stale exactly like a real model's). Everything
the benchmark measures - connection setup, upload, prefill (cached vs not),
time-to-first-token, decode speed, one-request-at-a-time throughput, token
billing including cancelled streams - follows config.LatencyProfile.
"""
from __future__ import annotations

import asyncio
import json
import random

from .config import LatencyProfile, Prices, TokenCounts
from .core import Frame, parse_intent


def oracle(frame: Frame, intent_text: str, standing: str | None, terse: bool) -> str:
    lay = frame.layout
    cmds: list[dict] = []
    if standing and lay.get("popup"):
        x, y = lay["popup"]
        cmds.append({"op": "click", "x": x, "y": y, "target": "popup_ok"})
    for tgt in parse_intent(intent_text or ""):
        if tgt in lay["buttons"]:
            x, y = lay["buttons"][tgt]
            cmds.append({"op": "click", "x": x, "y": y, "target": tgt})
    if not cmds:
        cmds = [{"op": "wait"}]
    if terse:
        return "\n".join(json.dumps(c, separators=(",", ":")) for c in cmds) + "\n"
    out = [f"Observation: the screenshot shows {len(lay['buttons'])} buttons"
           f"{' and an alert dialog' if lay.get('popup') else ''}. Let me work out what the user asked for.\n"]
    for c in cmds:
        if c["op"] == "click":
            out.append(f"Thought: I need to click the {c['target']} control. In the screenshot it is the element "
                       f"labelled {c['target'].upper()}, centred near ({c['x']}, {c['y']}). Clicking its centre "
                       f"should complete this step.\nAction: ")
        out.append(json.dumps(c) + "\n")
    return "".join(out)


def tokenize(text: str) -> list[str]:
    return [text[i:i + 4] for i in range(0, len(text), 4)]   # ~4 chars / token


class SimVLM:
    def __init__(self, prof: LatencyProfile = LatencyProfile(), toks: TokenCounts = TokenCounts(),
                 prices: Prices = Prices(), seed: int = 0):
        self.p, self.t, self.pr = prof, toks, prices
        self.rng = random.Random(seed)
        self.lock = asyncio.Lock()            # one request at a time per session -> ~2 FPS ceiling
        self.connected = False
        self.cache_warm = False
        self.stats = dict(requests=0, cancelled=0, in_tokens=0, cached_tokens=0, out_tokens=0)

    def _j(self, x: float, sigma: float | None = None) -> float:
        return x * self.rng.lognormvariate(0.0, self.p.jitter if sigma is None else sigma) if x > 0 else 0.0

    def cost_usd(self) -> float:
        s, pr = self.stats, self.pr
        return (s["in_tokens"] * pr.input + s["cached_tokens"] * pr.cached + s["out_tokens"] * pr.output) / 1e6

    async def connect(self) -> None:
        await asyncio.sleep(self._j(self.p.conn_setup))
        self.connected = True

    async def stream(self, frame: Frame, intent_text: str, standing: str | None, *, persistent: bool,
                     cache: bool, preuploaded: bool, terse: bool):
        async with self.lock:
            p = self.p
            self.stats["requests"] += 1
            cached = self.t.system if (cache and self.cache_warm) else 0
            uncached = self.t.system - cached + self.t.image + self.t.intent
            self.stats["in_tokens"] += uncached
            self.stats["cached_tokens"] += cached
            ttft = self._j(p.rtt / 2)
            if not (persistent and self.connected):
                ttft += self._j(p.conn_setup)
            if not preuploaded:
                ttft += self._j(p.upload_png)
            ttft += self._j(p.server_overhead)
            ttft += self._j(uncached / p.prefill_tps + cached / (p.prefill_tps * p.cached_speedup))
            ttft += self._j(p.rtt / 2)
            done = False
            try:
                await asyncio.sleep(ttft)
                if persistent:
                    self.connected = True
                if cache:
                    self.cache_warm = True
                for tok in tokenize(oracle(frame, intent_text, standing, terse)):
                    await asyncio.sleep(self._j(1.0 / p.decode_tps, p.jitter / 2))
                    self.stats["out_tokens"] += 1
                    yield tok
                done = True
            finally:
                if not done:
                    self.stats["cancelled"] += 1

    async def complete(self, *a, **kw) -> str:
        """Non-streaming call: same server time, result only usable at the end."""
        return "".join([c async for c in self.stream(*a, **kw)])
