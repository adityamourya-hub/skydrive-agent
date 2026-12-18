"""Stop, confirmation before destructive actions, and keeping the agent's own overlay out of its view."""
import asyncio

import numpy as np

from skydrive.agents import Flags, PipelinedAgent
from skydrive.config import SpeechProfile
from skydrive.core import OVERLAY_RECT, now
from skydrive.sim_desktop import Desktop
from skydrive.sim_model import SimVLM
from skydrive.sim_speech import speak


async def _agent(**kw):
    desk, model = Desktop(seed=2), SimVLM(seed=2)
    agent = PipelinedAgent(desk, model, Flags(), **kw)
    desk.subscribers.append(agent.on_frame)
    tasks = [asyncio.create_task(desk.run()), *agent.start()]
    await agent.warmup()
    await asyncio.sleep(0.2)
    return desk, model, agent, tasks


async def _done(tasks):
    for t in tasks:
        t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


def test_stop_prevents_the_click_and_cancels_work():
    async def run():
        desk, model, agent, tasks = await _agent()
        t_end = await speak(["click", "the", "blue", "button"], [agent.on_speech], SpeechProfile())
        await asyncio.sleep(max(0, t_end + 0.1 - now()))
        n0 = len(desk.clicks)
        agent.stop()
        assert not agent.busy()                          # stop is synchronous: nothing left to run
        await asyncio.sleep(1.5)
        assert len(desk.clicks) == n0
        # a new command resumes the agent
        await speak(["click", "the", "green", "button"], [agent.on_speech], SpeechProfile())
        await asyncio.sleep(1.0)
        assert desk.clicks[-1][3] == "green"
        await _done(tasks)
    asyncio.run(run())


def test_voice_stop():
    async def run():
        desk, model, agent, tasks = await _agent()
        await speak(["click", "red", "then", "blue", "then", "green"], [agent.on_speech], SpeechProfile())
        lim = now() + 3
        while not desk.clicks and now() < lim:
            await asyncio.sleep(0.002)
        await speak(["stop"], [agent.on_speech], SpeechProfile())
        n = len(desk.clicks)
        await asyncio.sleep(1.0)
        assert agent.halted and len(desk.clicks) == n
        await _done(tasks)
    asyncio.run(run())


def test_destructive_click_needs_a_yes():
    async def run():
        desk, model, agent, tasks = await _agent(confirm_targets=("red",), confirm_timeout=3)
        results = {}
        for answer in (["yes", "no", "wait"], ["no"], ["yes"]):
            n0 = len(desk.clicks)
            await speak(["click", "the", "red", "button"], [agent.on_speech], SpeechProfile())
            lim = now() + 3
            while agent.confirm_prompt is None and now() < lim:
                await asyncio.sleep(0.005)
            assert agent.confirm_prompt is not None
            await speak(answer, [agent.on_speech], SpeechProfile())
            await asyncio.sleep(1.0)
            results[" ".join(answer)] = [c[3] for c in desk.clicks[n0:]]
        assert results == {"yes no wait": [], "no": [], "yes": ["red"]}
        await _done(tasks)
    asyncio.run(run())


def test_overlay_is_invisible_to_capture_when_excluded():
    d = Desktop(seed=1)
    d.set_overlay("| watching")
    seen, hidden = d.render(include_overlay=True), d.render(include_overlay=False)
    x, y, w, h = OVERLAY_RECT
    assert not np.array_equal(seen[y:y + h, x:x + w], hidden[y:y + h, x:x + w])
    assert np.array_equal(np.delete(seen, slice(y, y + h), axis=0), np.delete(hidden, slice(y, y + h), axis=0))


def test_masking_hides_overlay_changes_from_the_change_gate():
    d = Desktop(seed=1)
    a = PipelinedAgent(d, SimVLM(), Flags(), "watch", hud=True, mask_overlay=True)
    d.set_overlay("| watching   1.0s")
    t1 = a._thumb(d.render())
    d.set_overlay("/ watching   1.1s")
    t2 = a._thumb(d.render())
    assert np.array_equal(t1, t2)


def test_a_missed_click_is_noticed_and_retried():
    async def run():
        desk, model, agent, tasks = await _agent()
        real_click, calls = desk.click, []

        def flaky_click(x, y):                       # the first click "slips" into empty space
            calls.append((x, y))
            return real_click(5, 350) if len(calls) == 1 else real_click(x, y)
        desk.click = flaky_click
        await speak(["click", "the", "blue", "button", "please"], [agent.on_speech], SpeechProfile())
        await asyncio.sleep(1.5)
        hits = [c[3] for c in desk.clicks]
        assert hits[0] is None and hits[-1] == "blue" and hits.count("blue") == 1
        assert agent.st["verify_failed"] >= 1 and agent.st["retries"] >= 1
        await _done(tasks)
    asyncio.run(run())
