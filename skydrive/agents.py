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
import re

from .core import (NO_WORDS, OVERLAY_RECT, STOP_WORDS, YES_WORDS, Action, CommandParser, Grounder,
                   IntentTracker, LatestSlot, now, thumb, visually_changed)


# ============================================================================ sequential
class SequentialAgent:
    def __init__(self, desktop, model, standing: str | None = None, prof: LatencyProfile = LatencyProfile()):
        self.desktop, self.model, self.standing, self.prof = desktop, model, standing, prof
        self.current = None
        self.q: asyncio.Queue[str] = asyncio.Queue()
        self.st: Counter = Counter()
        self.gen = 0               # bumped by stop(); results of an older generation are discarded
        self.halted = False
        self.in_call = False
        self.speaking = False
        self.drop_next_final = False

    def on_frame(self, fr) -> None:
        self.current = fr
        self.st["frames"] += 1

    def on_speech(self, ev) -> None:
        if ev.kind == "partial":
            self.speaking = True
            return
        if ev.kind == "final":
            self.speaking = False
            if self.drop_next_final:                # the sentence stop interrupted: never run it
                self.drop_next_final = False
                return
            if set(re.findall(r"[a-z]+", ev.text.lower())) & STOP_WORDS:
                self.stop()
                return
            self.halted = False
            self.q.put_nowait(ev.text)

    def stop(self) -> None:
        """Best a blocking loop can do: it cannot abort the HTTP call it is waiting on, but it
        throws the answer away and stops polling until the next command."""
        self.gen += 1
        self.halted = True
        self.drop_next_final = self.speaking
        self.st["stops"] += 1
        while not self.q.empty():
            self.q.get_nowait()

    def busy(self) -> bool:
        return self.in_call

    async def warmup(self) -> None:
        pass

    def start(self) -> list[asyncio.Task]:
        return [asyncio.create_task(self._loop())]

    async def _loop(self) -> None:
        while True:
            if self.halted:
                await asyncio.sleep(0.02)
                continue
            if self.standing:                       # continuous awareness = poll forever
                text = self.q.get_nowait() if not self.q.empty() else ""
            else:
                text = await self.q.get()
            gen = self.gen
            await asyncio.sleep(self.prof.capture)  # screenshot + PNG encode
            fr = self.current
            self.st["inferences"] += 1
            self.in_call = True
            try:
                resp = await self.model.complete(fr, text, self.standing, persistent=False, cache=False,
                                                 preuploaded=False, terse=False)
            finally:
                self.in_call = False
            if gen != self.gen:
                self.st["discarded_after_stop"] += 1
                continue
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
    verify: bool = True         # after each click, check the screen shows it worked; otherwise re-plan and retry
    max_retries: int = 2
    verify_window: float = 0.35

    @classmethod
    def none(cls) -> "Flags":
        return cls(persistent=False, cache=False, preupload=False, terse=False, stream_exec=False,
                   speculative=False, commit_gate=True, late_binding=False)

    def with_(self, **kw) -> "Flags":
        return replace(self, **kw)


class PipelinedAgent:
    def __init__(self, desktop, model, flags: Flags = Flags(), standing: str | None = None, *,
                 confirm_targets=(), confirm_timeout: float = 10.0, hud: bool = False,
                 mask_overlay: bool = False):
        """confirm_targets: targets treated as destructive - the agent asks before clicking them.
        hud: draw a live status overlay on the user's screen.
        mask_overlay: when the OS can't hide that overlay from capture, ignore its pixels in the change gate."""
        self.desktop, self.model, self.f, self.standing = desktop, model, flags, standing
        self.confirm_targets = set(confirm_targets)
        self.confirm_timeout = confirm_timeout
        self.pending_confirm: asyncio.Future | None = None
        self.confirm_prompt: str | None = None
        self.confirmed: set = set()
        self.hud, self.mask_overlay = hud, mask_overlay
        self.halted = False
        self._executing = False
        self.done_targets: dict = {}            # epoch -> targets whose click was confirmed (or is being checked)
        self.retries: Counter = Counter()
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
    def _thumb(self, img):
        if self.mask_overlay:                       # our own HUD is not "the screen changed"
            img = img.copy()
            x, y, w, h = OVERLAY_RECT
            img[y:y + h, x:x + w] = 0
        return thumb(img)

    def on_frame(self, fr) -> None:
        self.st["frames"] += 1
        self.latest.put(fr)
        if self.standing and self.f.change_gate and not self.watch_dirty and not self.halted:
            if self.last_infer_thumb is None or visually_changed(self._thumb(fr.img), self.last_infer_thumb):
                self.watch_dirty = True
                self.st["change_triggers"] += 1
                self.wake.set()

    # ------------------------------------------------------------------ listen
    def on_speech(self, ev) -> None:
        words = re.findall(r"[a-z]+", ev.text.lower())
        if words and words[-1] in STOP_WORDS and len(words) <= 3:
            if not self.halted:
                self.stop()                     # stopping is always safe: act on the first partial
            return
        if self.pending_confirm is not None and not self.pending_confirm.done():
            if set(words) & NO_WORDS:
                self.pending_confirm.set_result(False)          # "no" is safe: act at once
                return
            if set(words) & YES_WORDS:
                if ev.kind in ("commit", "final"):              # "yes" only after a pause: "yes... no wait" stays safe
                    self.pending_confirm.set_result(True)
                return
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
        if self.intent.targets:
            self.halted = False                 # a new command resumes a stopped agent
        if self.pending_confirm is not None and not self.pending_confirm.done():
            self.pending_confirm.set_result(False)       # new instruction voids the open question
        if self.inflight and not self.inflight[0].done() and self.inflight[1] is not None \
                and self.inflight[1] != self.intent.epoch:
            self.inflight[0].cancel()                       # user changed their mind: stop paying for it
            self.st["cancelled_inferences"] += 1
        if self.f.speculative and self.intent.targets:
            self.wake.set()

    # ------------------------------------------------------------------ control
    def stop(self) -> None:
        """Emergency stop: cancel the model call in flight, drop every queued action, void any open
        confirmation and refuse to act until a new command (or resume()) arrives."""
        self.halted = True
        self.st["stops"] += 1
        if self.inflight and not self.inflight[0].done():
            self.inflight[0].cancel()
            self.st["cancelled_inferences"] += 1
        while not self.actions.empty():
            self.actions.get_nowait()
            self.st["dropped_on_stop"] += 1
        if self.pending_confirm is not None and not self.pending_confirm.done():
            self.pending_confirm.set_result(False)
        self.done_epoch = self.intent.epoch

    def resume(self) -> None:
        self.halted = False
        self.watch_dirty = bool(self.standing)
        self.wake.set()

    def confirm(self, ok: bool = True) -> None:
        """Answer an open confirmation from a button or hotkey instead of by voice."""
        if self.pending_confirm is not None and not self.pending_confirm.done():
            self.pending_confirm.set_result(ok)

    def busy(self) -> bool:
        return bool(self.inflight and not self.inflight[0].done()) or not self.actions.empty() or self._executing

    async def _ask_confirm(self, a: Action) -> bool:
        self.st["confirm_requested"] += 1
        fut = asyncio.get_running_loop().create_future()
        self.pending_confirm = fut
        self.confirm_prompt = f"{a.cmd.get('target', '?').upper()}? yes / no"
        try:
            return await asyncio.wait_for(fut, self.confirm_timeout)
        except asyncio.TimeoutError:
            self.st["confirm_timeout"] += 1
            return False
        finally:
            self.pending_confirm = None
            self.confirm_prompt = None

    async def _hud_loop(self) -> None:
        set_overlay = getattr(self.desktop, "set_overlay", None)
        if set_overlay is None:
            return
        spin, i = "|/-\\", 0
        while True:
            i += 1
            if self.confirm_prompt:
                txt = "confirm " + self.confirm_prompt
            elif self.halted:
                txt = "STOPPED"
            elif self.inflight and not self.inflight[0].done():
                txt = f"{spin[i % 4]} thinking"
            else:
                txt = f"{spin[i % 4]} watching  {i / 10:6.1f}s"     # a live HUD animates even when idle
            set_overlay(txt, i)
            await asyncio.sleep(0.1)

    # ------------------------------------------------------------------ infer
    async def warmup(self) -> None:
        if self.f.persistent:
            await self.model.connect()

    def start(self) -> list[asyncio.Task]:
        if self.standing:
            self.wake.set()                                  # take a first look immediately
        tasks = [asyncio.create_task(self._infer_loop()), asyncio.create_task(self._exec_loop())]
        if self.hud:
            tasks.append(asyncio.create_task(self._hud_loop()))
        return tasks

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
            if self.halted:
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
            self.last_infer_thumb = self._thumb(fr.img)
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
    # ------------------------------------------------------------------ verify
    @staticmethod
    def _patch(img, x, y, pw: int = 80, ph: int = 34):
        H, W = img.shape[:2]
        x0 = int(min(max(0, x - pw // 2), W - pw))
        y0 = int(min(max(0, y - ph // 2), H - ph))
        tpl = img[y0:y0 + ph, x0:x0 + pw]
        return tpl.copy() if tpl.std() >= 3 else None

    @staticmethod
    def _effect_seen(img, x, y, tpl, target, r: int = 30) -> bool:
        """Did the click visibly do what we wanted? A pressed button shows its inverted look; a dismissed
        dialog is simply gone from where we clicked."""
        import cv2
        import numpy as np
        ph, pw = tpl.shape
        H, W = img.shape[:2]
        x0, y0 = int(max(0, x - pw // 2 - r)), int(max(0, y - ph // 2 - r))
        win = img[y0:min(H, y0 + ph + 2 * r), x0:min(W, x0 + pw + 2 * r)]
        if win.shape[0] < ph or win.shape[1] < pw:
            return False
        if target == "popup_ok":
            return float(np.nan_to_num(cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)).max()) < 0.6
        return float(np.nan_to_num(cv2.matchTemplate(win, 255 - tpl, cv2.TM_CCOEFF_NORMED)).max()) >= 0.7

    async def _verify(self, a: Action, x, y, tpl, t_click) -> None:
        tgt, deadline = a.cmd.get("target"), t_click + self.f.verify_window
        while now() < deadline:
            await asyncio.sleep(1 / 30)
            fr = self.latest.peek()
            if fr is not None and fr.t > t_click and self._effect_seen(fr.img, x, y, tpl, tgt):
                self.st["verified"] += 1
                return
        self.st["verify_failed"] += 1
        if self.halted or (a.epoch is not None and a.epoch != self.intent.epoch):
            return
        self.done_targets.get(a.epoch, set()).discard(tgt)
        key = (a.epoch, tgt)
        if self.retries[key] >= self.f.max_retries:
            self.st["gave_up"] += 1
            return
        self.retries[key] += 1
        self.st["retries"] += 1
        self._reinfer(a)

    def _reinfer(self, a: Action) -> None:
        if a.epoch is None:
            self.watch_dirty = True
        elif a.epoch == self.intent.epoch:
            self.done_epoch = -1
        self.wake.set()

    async def _exec_loop(self) -> None:
        while True:
            self._executing = False
            a = await self.actions.get()
            self._executing = True
            if a.cmd.get("op") != "click":
                continue
            if self.halted:
                self.st["dropped_on_stop"] += 1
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
            confirmed = False
            key = (a.epoch, a.cmd.get("target"))
            if a.cmd.get("target") in self.confirm_targets:
                if key not in self.confirmed:
                    ok = await self._ask_confirm(a)
                    if not ok or self.halted or (a.epoch is not None and a.epoch != self.intent.epoch):
                        self.st["confirm_denied"] += 1
                        continue
                    self.confirmed.add(key)
                confirmed = True                            # waiting for a human is not staleness
            if self.halted:
                self.st["dropped_on_stop"] += 1
                continue
            if not confirmed and now() - a.frame.t > self.f.max_age:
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
            if self.halted:                                 # stop can land while we were grounding
                self.st["dropped_on_stop"] += 1
                continue
            tgt = a.cmd.get("target")
            done = self.done_targets.setdefault(a.epoch, set())
            if tgt in done:                                 # a retry re-plans everything: never redo a confirmed step
                self.st["skipped_already_done"] += 1
                continue
            tpl = self._patch(a.frame.img, a.cmd["x"], a.cmd["y"])
            t_click = now()
            self.desktop.click(x, y)
            self.st["clicks"] += 1
            done.add(tgt)
            if self.f.verify and tpl is not None:
                asyncio.create_task(self._verify(a, x, y, tpl, t_click))
