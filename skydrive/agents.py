"""The two agents under test.

SequentialAgent - the textbook loop:
    wait for final transcript -> screenshot -> new HTTPS call (PNG, no cache,
    think-then-act output, non-streaming) -> execute all actions -> repeat.

PipelinedAgent  - four concurrent loops sharing versioned state:
    observe  : 30 FPS frames -> LatestSlot (drop stale), cheap change gate
    listen   : streaming STT partials -> IntentTracker (epochs), VAD commit
    infer    : one request in flight; fires on meaningful change only;
               cancels itself when the intent epoch moves on
    execute  : runs each command as soon as its JSON closes; drops stale
               epochs; waits for VAD commit before voice actions; re-grounds
               coordinates on the newest frame (late binding)
Each optimisation is a flag so the benchmark can ablate them one at a time.
"""
from __future__ import annotations

import asyncio
from collections import Counter
from contextlib import aclosing
from dataclasses import dataclass, replace

from .config import LatencyProfile
from .core import (Action, CommandParser, Grounder, IntentTracker, LatestSlot, now, thumb,
                   visually_changed)


# ============================================================================ sequential
class SequentialAgent:
    def __init__(self, desktop, model, standing: str | None = None, prof: LatencyProfile = LatencyProfile()):
        self.desktop, self.model, self.standing, self.prof = desktop, model, standing, prof
        self.current = None
        self.q: asyncio.Queue[str] = asyncio.Queue()
        self.st: Counter = Counter()

    def on_frame(self, fr) -> None:
        self.current = fr
        self.st["frames"] += 1

    def on_speech(self, ev) -> None:
        if ev.kind == "final":
            self.q.put_nowait(ev.text)

    async def warmup(self) -> None:
        pass

    def start(self) -> list[asyncio.Task]:
        return [asyncio.create_task(self._loop())]

    async def _loop(self) -> None:
        while True:
            if self.standing:                       # continuous awareness = poll forever
                text = self.q.get_nowait() if not self.q.empty() else ""
            else:
                text = await self.q.get()
            await asyncio.sleep(self.prof.capture)  # screenshot + PNG encode
            fr = self.current
            self.st["inferences"] += 1
            resp = await self.model.complete(fr, text, self.standing, persistent=False, cache=False,
                                             preuploaded=False, terse=False)
            for cmd in CommandParser().feed(resp):
                if cmd.get("op") == "click":
                    self.desktop.click(cmd["x"], cmd["y"])


# ============================================================================ pipelined
@dataclass
class Flags:
    persistent: bool = True     # keep-alive / websocket session, pre-warmed
    cache: bool = True          # static prefix first -> prompt cache hits
    preupload: bool = True      # frames streamed to the session as they change (off the critical path)
    terse: bool = True          # minimal reasoning: emit actions only
    stream_exec: bool = True    # execute each command when its JSON closes
    speculative: bool = True    # infer on STT partials, not on the final transcript
    commit_gate: bool = True    # ...but only *execute* voice actions after VAD commit
    late_binding: bool = True   # re-ground coordinates on the newest frame before clicking
    change_gate: bool = True    # standing watch: infer only when the screen meaningfully changed
    heartbeat: float = 20.0     # standing watch safety net (seconds)
    watch_backoff: float = 2.0  # max gap between watch-only calls while the screen keeps changing for nothing
    max_age: float = 2.5        # drop actions computed from frames older than this

    @classmethod
    def none(cls) -> "Flags":
        return cls(persistent=False, cache=False, preupload=False, terse=False, stream_exec=False,
                   speculative=False, commit_gate=True, late_binding=False)

    def with_(self, **kw) -> "Flags":
        return replace(self, **kw)


class PipelinedAgent:
    def __init__(self, desktop, model, flags: Flags = Flags(), standing: str | None = None):
        self.desktop, self.model, self.f, self.standing = desktop, model, flags, standing
        self.latest = LatestSlot()
        self.intent = IntentTracker()
        self.actions: asyncio.Queue[Action] = asyncio.Queue()
        self.wake = asyncio.Event()
        self.inflight: tuple[asyncio.Task, int | None] | None = None
        self.rerun = False
        self.done_epoch = 0
        self.watch_dirty = False
        self.last_infer_thumb = None
        self.grounder = Grounder()
        self.watch_gap = 0.0            # adaptive: doubles on each fruitless watch call, resets on action/calm
        self.last_watch_t = -1e9
        self._delayed = None
        self.st: Counter = Counter()

    # ------------------------------------------------------------------ observe
    def on_frame(self, fr) -> None:
        self.st["frames"] += 1
        self.latest.put(fr)
        if self.standing and self.f.change_gate and not self.watch_dirty:
            if self.last_infer_thumb is None or visually_changed(thumb(fr.img), self.last_infer_thumb):
                self.watch_dirty = True
                self.st["change_triggers"] += 1
                self.wake.set()

    # ------------------------------------------------------------------ listen
    def on_speech(self, ev) -> None:
        it = self.intent
        if ev.kind == "partial":
            if it.update(ev.text):
                self._epoch_changed()
        elif ev.kind == "commit":
            it.commit()
        elif ev.kind == "final":
            if it.update(ev.text):
                self._epoch_changed()
            it.final = True
            it.commit()
            if not self.f.speculative:
                self.wake.set()

    def _epoch_changed(self) -> None:
        if self.inflight and not self.inflight[0].done() and self.inflight[1] is not None \
                and self.inflight[1] != self.intent.epoch:
            self.inflight[0].cancel()                       # user changed their mind: stop paying for it
            self.st["cancelled_inferences"] += 1
        if self.f.speculative and self.intent.targets:
            self.wake.set()

    # ------------------------------------------------------------------ infer
    async def warmup(self) -> None:
        if self.f.persistent:
            await self.model.connect()

    def start(self) -> list[asyncio.Task]:
        if self.standing:
            self.wake.set()                                  # take a first look immediately
        return [asyncio.create_task(self._infer_loop()), asyncio.create_task(self._exec_loop())]

    async def _infer_loop(self) -> None:
        while True:
            timeout = self.f.heartbeat if self.standing else None
            try:
                await asyncio.wait_for(self.wake.wait(), timeout)
            except asyncio.TimeoutError:
                self.watch_dirty = True
                self.st["heartbeats"] += 1
            self.wake.clear()
            if self.inflight and not self.inflight[0].done():
                self.rerun = True                           # back-pressure: one request in flight
                continue
            it = self.intent
            goal = bool(it.targets) and it.epoch != self.done_epoch and (self.f.speculative or it.final)
            watch = bool(self.standing) and (self.watch_dirty or not self.f.change_gate)
            if not (goal or watch):
                continue
            if watch and not goal and self.f.change_gate:
                t = now()
                if t - self.last_watch_t > 3.0:          # screen was calm for a while: be responsive again
                    self.watch_gap = 0.0
                wait = self.last_watch_t + self.watch_gap - t
                if wait > 0:                              # busy screen, nothing found lately: back off
                    if self._delayed is None:
                        self._delayed = asyncio.get_running_loop().call_later(wait, self._delayed_wake)
                    self.st["watch_deferred"] += 1
                    continue
                self.last_watch_t = t
            epoch = it.epoch if goal else None
            text = it.text if goal else ""
            self.watch_dirty = False
            fr = self.latest.get()                          # always the newest frame
            self.last_infer_thumb = thumb(fr.img)
            task = asyncio.create_task(self._infer(fr, epoch, text))
            self.inflight = (task, epoch)
            task.add_done_callback(self._infer_done)

    def _delayed_wake(self) -> None:
        self._delayed = None
        self.wake.set()

    def _infer_done(self, _task) -> None:
        if self.rerun or (self.standing and not self.f.change_gate):
            self.rerun = False
            self.wake.set()

    async def _infer(self, fr, epoch, text) -> None:
        self.st["inferences"] += 1
        parser, held, parser_found = CommandParser(), [], [False]
        gen = self.model.stream(fr, text, self.standing, persistent=self.f.persistent, cache=self.f.cache,
                                preuploaded=self.f.preupload, terse=self.f.terse)
        async with aclosing(gen):
            async for chunk in gen:
                for cmd in parser.feed(chunk):
                    parser_found[0] |= cmd.get("op") == "click"
                    a = Action(cmd, epoch, fr, now())
                    if self.f.stream_exec:
                        self.actions.put_nowait(a)
                    else:
                        held.append(a)
        for a in held:
            self.actions.put_nowait(a)
        if epoch is not None and epoch == self.intent.epoch:
            self.done_epoch = epoch
        if epoch is None:                                   # watch-only call: adapt the watch rate
            found = any(a.cmd.get("op") == "click" for a in held) or parser_found[0]
            self.watch_gap = 0.0 if found else min(max(0.25, self.watch_gap * 2), self.f.watch_backoff)

    # ------------------------------------------------------------------ execute
    def _reinfer(self, a: Action) -> None:
        if a.epoch is None:
            self.watch_dirty = True
        elif a.epoch == self.intent.epoch:
            self.done_epoch = -1
        self.wake.set()

    async def _exec_loop(self) -> None:
        while True:
            a = await self.actions.get()
            if a.cmd.get("op") != "click":
                continue
            if a.epoch is not None:
                if a.epoch != self.intent.epoch:
                    self.st["dropped_stale_epoch"] += 1
                    continue
                if self.f.commit_gate:
                    while self.intent.committed_epoch < a.epoch and self.intent.epoch == a.epoch:
                        await self.intent.wait_change()
                    if self.intent.epoch != a.epoch:
                        self.st["dropped_stale_epoch"] += 1
                        continue
            if now() - a.frame.t > self.f.max_age:
                self.st["dropped_too_old"] += 1
                self._reinfer(a)
                continue
            x, y = a.cmd["x"], a.cmd["y"]
            if self.f.late_binding:
                cur = self.latest.get()
                if cur.version != a.frame.version:
                    r = self.grounder.resolve(a.frame.img, x, y, cur.img)
                    if r is None:
                        self.st["dropped_target_lost"] += 1
                        self._reinfer(a)
                        continue
                    x, y, how = r
                    self.st[f"ground_{how}"] += 1
            self.desktop.click(x, y)
            self.st["clicks"] += 1
