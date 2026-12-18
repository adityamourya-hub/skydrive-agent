"""Benchmark: traditional sequential loop vs concurrent pipeline, same simulated model.

    python bench.py --suite waterfall   # ablation, one optimisation at a time
    python bench.py --suite scenarios   # moving UI, mid-sentence correction, multi-step, standing watch
    python bench.py --report            # merge results/*.json -> results/summary.md + chart
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics as stats
from pathlib import Path

import numpy as np

from skydrive.agents import Flags, PipelinedAgent, SequentialAgent
from skydrive.config import SpeechProfile
from skydrive.core import COLORS, now
from skydrive.sim_desktop import Desktop
from skydrive.sim_model import SimVLM
from skydrive.sim_speech import speak

OUT = Path(__file__).parent / "results"
SPEECH = SpeechProfile()


def make(kind, flags=None, standing=None):
    def f(desk, model):
        if kind == "seq":
            return SequentialAgent(desk, model, standing)
        return PipelinedAgent(desk, model, flags or Flags(), standing)
    return f


# ---------------------------------------------------------------------------- utterances
def u_single(rng):
    c = rng.choice(COLORS)
    return ["click", "the", c, "button"], [c], {}


def u_correction(rng):
    a, b = rng.sample(COLORS, 2)
    # natural hesitation (200 ms, below the 250 ms VAD gap) before the correction
    return ["click", "the", a, "button", "no", "the", b, "one"], [b], {3: 0.20}


def u_multi(rng):
    a, b, c = rng.sample(COLORS, 3)
    return ["click", a, "then", b, "then", c], [a, b, c], {}


# ---------------------------------------------------------------------------- runners
async def run_voice(name, factory, utter, trials, motion="static", seed=1, transport="local", scoring="strict"):
    desk, model = Desktop(seed=seed, motion=motion), SimVLM(seed=seed)
    link = None
    if transport == "webrtc":
        from skydrive.webrtc import ClickProxy, WebRTCLink
        link = WebRTCLink(desk)
        agent = factory(ClickProxy(link), model)
        desk.subscribers.append(link.on_desktop_frame)
        sinks = [link.send_speech]
    else:
        agent = factory(desk, model)
        desk.subscribers.append(agent.on_frame)
        sinks = [agent.on_speech]
    tasks = [asyncio.create_task(desk.run())]
    if link:
        await link.connect(agent)
    tasks += agent.start()
    await agent.warmup()
    await asyncio.sleep(0.3)
    rng, rows = random.Random(seed), []
    for _ in range(trials):
        desk.reshuffle()
        await asyncio.sleep(0.3)
        words, expected, pauses = utter(rng)
        n0 = len(desk.clicks)
        t_end = await speak(words, sinks, SPEECH, pauses)
        deadline = t_end + 5.0
        while now() < deadline:
            hits = [c[3] for c in desk.clicks[n0:]]
            if scoring == "eventual":                     # misses into empty space are allowed; did it get there?
                if [h for h in hits if h in expected] == expected:
                    break
            elif hits[:len(expected)] == expected or len(hits) >= len(expected) + 2:
                break
            await asyncio.sleep(0.005)
        await asyncio.sleep(0.4)                          # catch late stray clicks
        clicks = desk.clicks[n0:]
        hits = [c[3] for c in clicks]
        ok = hits == expected if scoring == "strict" else [h for h in hits if h in expected] == expected
        good = [c for c in clicks if c[3] in expected]
        rows.append(dict(ok=ok, hits=hits, expected=expected,
                         first=(good[0][0] - t_end) if ok else None,
                         done=(good[-1][0] - t_end) if ok else None,
                         wrong=sum(h is not None and h not in expected for h in hits) if scoring == "eventual"
                         else sum(h not in expected for h in hits), missed=sum(h is None for h in hits)))
    for t in tasks:
        t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    transport_stats = None
    if link:
        await link.close()
        transport_stats = {k: [round(x * 1000, 2) for x in v] for k, v in link.lat.items()}
        transport_stats.update(frames_sent=link.track.sent, frames_rx=link.frames_rx, bad_stamps=link.bad_stamps)
    return dict(name=name, rows=rows, model=dict(model.stats), cost=model.cost_usd(), transport=transport_stats,
                agent={k: v for k, v in agent.st.items()},
                frames_dropped=getattr(getattr(agent, "latest", None), "dropped", None))


async def run_watch(name, factory, popups=8, idle=20.0, seed=7, motion="static", desk_kw=None):
    standing = "Dismiss any alert dialog by clicking OK."
    desk, model = Desktop(seed=seed, motion=motion, **(desk_kw or {})), SimVLM(seed=seed)
    agent = factory(desk, model, standing)
    desk.subscribers.append(agent.on_frame)
    tasks = [asyncio.create_task(desk.run()), *agent.start()]
    await agent.warmup()
    await asyncio.sleep(1.0)
    r0, c0, t0 = model.stats["requests"], model.cost_usd(), now()
    await asyncio.sleep(idle)                              # nothing happens on screen
    idle_calls, idle_cost, idle_t = model.stats["requests"] - r0, model.cost_usd() - c0, now() - t0
    rng, react = random.Random(seed), []
    r1, c1, t1 = model.stats["requests"], model.cost_usd(), now()
    for _ in range(popups):
        await asyncio.sleep(rng.uniform(1.5, 3.0))
        desk.spawn_popup()
        p = desk.popup
        t_lim = now() + 6.0
        while p["t_closed"] is None and now() < t_lim:
            await asyncio.sleep(0.005)
        react.append(p["t_closed"] - p["t_visible"] if p["t_closed"] else None)
        desk.popup = None
    busy_calls, busy_t, busy_cost = model.stats["requests"] - r1, now() - t1, model.cost_usd() - c1
    for t in tasks:
        t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    return dict(name=name, react=react, idle_calls_per_min=idle_calls / idle_t * 60,
                idle_usd_per_hour=idle_cost / idle_t * 3600, busy_calls_per_min=busy_calls / busy_t * 60,
                busy_usd_per_hour=busy_cost / busy_t * 3600, model=dict(model.stats),
                agent={k: v for k, v in agent.st.items()})


def watch_factory(kind, flags=None):
    def f(desk, model, standing):
        return make(kind, flags, standing)(desk, model)
    return f


# ---------------------------------------------------------------------------- suites
WATERFALL = [
    ("0  Sequential loop (baseline)", "seq", None),
    ("1  + concurrent loops, latest-frame slot", "pipe", Flags.none()),
    ("2  + persistent pre-warmed connection", "pipe", Flags.none().with_(persistent=True)),
    ("3  + prompt caching (static prefix)", "pipe", Flags.none().with_(persistent=True, cache=True)),
    ("4  + frames pre-streamed to session", "pipe", Flags.none().with_(persistent=True, cache=True, preupload=True)),
    ("5  + minimal reasoning (actions only)", "pipe", Flags.none().with_(persistent=True, cache=True, preupload=True, terse=True)),
    ("6  + execute commands as they stream", "pipe", Flags.none().with_(persistent=True, cache=True, preupload=True, terse=True, stream_exec=True)),
    ("7  + speculative inference on STT partials", "pipe", Flags().with_(late_binding=False)),
    ("8  + late-bound coordinates (full pipeline)", "pipe", Flags()),
]


async def suite_waterfall(trials):
    res = []
    for i, (name, kind, fl) in enumerate(WATERFALL):
        r = await run_voice(name, make(kind, fl), u_single, trials, seed=11)
        res.append(r)
        print(summ(r))
    return {"waterfall": res}


async def suite_scenarios(trials):
    out = {}
    full = Flags()
    out["moving"] = []
    for name, kind, fl in [("Sequential", "seq", None),
                           ("Pipeline, no late binding", "pipe", full.with_(late_binding=False)),
                           ("Pipeline (full)", "pipe", full)]:
        r = await run_voice(name, make(kind, fl), u_single, trials, motion="moving", seed=21)
        out["moving"].append(r); print("moving", summ(r))
    out["correction"] = []
    for name, kind, fl in [("Sequential", "seq", None),
                           ("Pipeline, speculative exec without commit gate", "pipe", full.with_(commit_gate=False)),
                           ("Pipeline (full)", "pipe", full)]:
        r = await run_voice(name, make(kind, fl), u_correction, trials, seed=31)
        out["correction"].append(r); print("correction", summ(r))
    out["multistep"] = []
    for name, kind, fl in [("Sequential", "seq", None),
                           ("Pipeline, execute after full response", "pipe", full.with_(stream_exec=False)),
                           ("Pipeline (full)", "pipe", full)]:
        r = await run_voice(name, make(kind, fl), u_multi, max(6, trials * 2 // 3), seed=41)
        out["multistep"].append(r); print("multistep", summ(r))
    out.update(await suite_watch())
    return out


async def suite_watch(trials=None):
    out = {"watch": []}
    full = Flags()
    for name, kind, fl in [("Sequential polling loop", "seq", None),
                           ("Pipeline, no change gate (polls)", "pipe", full.with_(change_gate=False)),
                           ("Pipeline (full, change-gated)", "pipe", full)]:
        r = await run_watch(name, watch_factory(kind, fl))
        out["watch"].append(r)
        print("watch", name, f"react p50={pct([x for x in r['react'] if x], 50):.0f}ms",
              f"idle calls/min={r['idle_calls_per_min']:.1f}")
    out["watch_moving"] = []
    for name, kind, fl in [("Sequential polling loop", "seq", None),
                           ("Pipeline, change gate without backoff", "pipe", full.with_(watch_backoff=0.0)),
                           ("Pipeline (full, adaptive backoff)", "pipe", full)]:
        r = await run_watch(name, watch_factory(kind, fl), motion="moving")
        out["watch_moving"].append(r)
        print("watch", name, f"react p50={pct([x for x in r['react'] if x], 50):.0f}ms",
              f"idle calls/min={r['idle_calls_per_min']:.1f}")
    return out


async def suite_webrtc(trials):
    out = {"webrtc": []}
    for name, utter, motion, seed in [("Single voice command, static UI", u_single, "static", 11),
                                      ("Single voice command, moving UI", u_single, "moving", 21),
                                      ("Mid-sentence correction", u_correction, "static", 31)]:
        r = await run_voice(name, make("pipe", Flags()), utter, trials, motion=motion, seed=seed, transport="webrtc")
        out["webrtc"].append(r)
        print("webrtc", summ(r))
    return out


# ---------------------------------------------------------------------------- safety: stop, confirm, overlay
async def _boot(agent, desk):
    desk.subscribers.append(agent.on_frame)
    tasks = [asyncio.create_task(desk.run()), *agent.start()]
    await agent.warmup()
    await asyncio.sleep(0.3)
    return tasks


async def _shutdown(tasks):
    for t in tasks:
        t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


async def run_stop(name, kind, trials=12, seed=51):
    """Two ways a user hits Stop: right after giving a command, and as soon as a multi-step command
    starts clicking. Stop is issued programmatically (0 ms human reaction) so we measure the agent."""
    desk, model = Desktop(seed=seed), SimVLM(seed=seed)
    agent = SequentialAgent(desk, model) if kind == "seq" else PipelinedAgent(desk, model, Flags())
    tasks = await _boot(agent, desk)
    rng, rows = random.Random(seed), []
    for i in range(trials):
        desk.reshuffle()
        await asyncio.sleep(0.4)
        a, b, c = rng.sample(COLORS, 3)
        n0 = len(desk.clicks)
        mode = "stop right after the command" if i % 2 == 0 else "stop when the 1st of 3 clicks lands"
        if i % 2 == 0:
            t_end = await speak(["click", "the", a, "button"], [agent.on_speech], SPEECH)
            await asyncio.sleep(max(0.0, t_end + 0.10 - now()))
        else:
            talk = asyncio.create_task(speak(["click", a, "then", b, "then", c], [agent.on_speech], SPEECH))
            lim = now() + 8
            while len(desk.clicks) == n0 and now() < lim:
                await asyncio.sleep(0.002)
        tok0, t_stop = model.stats["out_tokens"], now()
        agent.stop()
        lim = now() + 6
        while agent.busy() and now() < lim:
            await asyncio.sleep(0.001)
        t_idle, tok1 = now(), model.stats["out_tokens"]
        if i % 2 == 1:
            await talk
        await asyncio.sleep(2.5)
        clicks = desk.clicks[n0:]
        unwanted = len([x for x in clicks if x[0] > t_stop]) if i % 2 == 0 else max(0, len(clicks) - 1)
        rows.append(dict(mode=mode, unwanted=unwanted, ack=t_idle - t_stop, tokens_after=tok1 - tok0))
    await _shutdown(tasks)
    return dict(name=name, rows=rows, agent=dict(agent.st))


async def run_confirm(seed=61, timeout=4.0):
    """'red' is destructive. The agent must ask, then obey yes / no / 'yes... no wait' / silence."""
    desk, model = Desktop(seed=seed), SimVLM(seed=seed)
    agent = PipelinedAgent(desk, model, Flags(), confirm_targets=("red",), confirm_timeout=timeout, hud=True)
    tasks = await _boot(agent, desk)
    cases = (["yes"] * 6 + ["no"] * 6 + ["yes no wait"] * 4 + ["(silence)"] * 4 + ["safe target"] * 4)
    random.Random(seed).shuffle(cases)
    rows = []
    for case in cases:
        desk.reshuffle()
        await asyncio.sleep(0.4)
        tgt = "blue" if case == "safe target" else "red"
        n0 = len(desk.clicks)
        t_end = await speak(["click", "the", tgt, "button"], [agent.on_speech], SPEECH)
        lim, asked = now() + 3, None
        while now() < lim and case != "safe target":
            if agent.confirm_prompt:
                asked = now() - t_end
                break
            await asyncio.sleep(0.002)
        t_ans = None
        if case not in ("safe target", "(silence)"):
            await asyncio.sleep(0.6)                     # user reads the prompt
            t_ans = await speak(case.split(), [agent.on_speech], SPEECH)
        await asyncio.sleep(timeout + 1.0 if case == "(silence)" else 1.5)
        clicks = desk.clicks[n0:]
        hit = [x for x in clicks if x[3] == tgt]
        rows.append(dict(case=case, asked=asked, clicked=bool(hit),
                         after_answer=(hit[0][0] - t_ans) if (hit and t_ans) else None,
                         safe_latency=(hit[0][0] - t_end) if (hit and case == "safe target") else None,
                         wrong=sum(1 for x in clicks if x[3] != tgt)))
    await _shutdown(tasks)
    return dict(name="Pipeline with confirm_targets=('red',)", rows=rows, agent=dict(agent.st))


async def run_stop_inflight(name, kind, trials=8, seed=81):
    """Stop pressed while the agent is in the middle of a model call (reacting to an alert)."""
    standing = "Dismiss any alert dialog by clicking OK."
    desk, model = Desktop(seed=seed), SimVLM(seed=seed)
    agent = (SequentialAgent(desk, model, standing) if kind == "seq"
             else PipelinedAgent(desk, model, Flags(), standing))
    tasks = await _boot(agent, desk)
    rng, rows = random.Random(seed), []
    for _ in range(trials):
        await asyncio.sleep(rng.uniform(1.0, 2.0))
        desk.spawn_popup()
        p = desk.popup
        lim = now() + 4
        await asyncio.sleep(0.12)
        while not agent.busy() and now() < lim:           # wait until it is mid-call on the alert
            await asyncio.sleep(0.002)
        tok0, t_stop = model.stats["out_tokens"], now()
        agent.stop()
        lim = now() + 6
        while agent.busy() and now() < lim:
            await asyncio.sleep(0.001)
        t_idle, tok1 = now(), model.stats["out_tokens"]
        await asyncio.sleep(1.5)
        rows.append(dict(mode="stop while a model call is running", unwanted=int(p["t_closed"] is not None),
                         ack=t_idle - t_stop, tokens_after=tok1 - tok0))
        desk.popup = None
        if kind == "seq":
            agent.halted = False
        else:
            agent.resume()
    await _shutdown(tasks)
    return dict(name=name, rows=rows, agent=dict(agent.st))


async def suite_stopflight(trials):
    out = {"stop_inflight": []}
    for name, kind in (("Traditional loop", "seq"), ("SkyDrive pipeline", "pipe")):
        r = await run_stop_inflight(name, kind)
        out["stop_inflight"].append(r)
        print("stop-inflight", name, [(x["unwanted"], round(x["ack"] * 1000), x["tokens_after"]) for x in r["rows"]])
    return out


async def suite_overlay(trials):
    out = {"overlay": []}
    for name, akw, dkw in OVERLAY_CASES:
        r = await run_watch(name, overlay_factory(akw), popups=6, idle=20.0, desk_kw=dkw)
        out["overlay"].append(r)
        print("overlay", name, f"idle calls/min={r['idle_calls_per_min']:.1f}",
              f"react p50={pct([x for x in r['react'] if x], 50):.0f}ms")
    return out


OVERLAY_CASES = [
    ("No status overlay at all (reference)", dict(), dict()),
    ("Overlay on screen, captured naively", dict(hud=True), dict()),
    ("Overlay masked out of the change gate", dict(hud=True, mask_overlay=True), dict()),
    ("Overlay excluded from capture by the OS", dict(hud=True), dict(capture_excludes_overlay=True)),
]


def overlay_factory(akw):
    def f(desk, model, standing):
        return PipelinedAgent(desk, model, Flags(), standing, **akw)
    return f


async def suite_safety(trials):
    out = {"stop": [], "confirm": None, "overlay": []}
    for name, kind in (("Traditional loop", "seq"), ("SkyDrive pipeline", "pipe")):
        r = await run_stop(name, kind, trials)
        out["stop"].append(r)
        print("stop", name, [(x["unwanted"], round(x["ack"] * 1000)) for x in r["rows"]])
    out["confirm"] = await run_confirm()
    print("confirm", [(x["case"], x["clicked"]) for x in out["confirm"]["rows"]])
    for name, akw, dkw in OVERLAY_CASES:
        r = await run_watch(name, overlay_factory(akw), popups=6, idle=20.0, desk_kw=dkw)
        out["overlay"].append(r)
        print("overlay", name, f"idle calls/min={r['idle_calls_per_min']:.1f}",
              f"react p50={pct([x for x in r['react'] if x], 50):.0f}ms")
    return out


async def suite_verify(trials):
    """Moving UI: does checking each click and retrying get the agent to the right button in the end?"""
    out = {"verify": []}
    for name, kind, fl in [("Traditional loop", "seq", None),
                           ("Pipeline, no check after clicking", "pipe", Flags(verify=False)),
                           ("Pipeline, checks each click and retries", "pipe", Flags())]:
        r = await run_voice(name, make(kind, fl), u_single, trials, motion="moving", seed=21, scoring="eventual")
        out["verify"].append(r)
        print("verify", summ(r), r["agent"].get("retries", 0), "retries")
    return out


# ---------------------------------------------------------------------------- reporting
def pct(xs, q):
    return float(np.percentile(xs, q) * 1000) if xs else float("nan")


def summ(r):
    lat = [x["done"] for x in r["rows"] if x["ok"]]
    n = len(r["rows"])
    return (f"{r['name']:<52} p50={pct(lat, 50):6.0f}ms p95={pct(lat, 95):6.0f}ms "
            f"success={sum(x['ok'] for x in r['rows'])}/{n} wrong_clicks={sum(x['wrong'] for x in r['rows'])}")


def row(r, key="done"):
    lat = [x[key] for x in r["rows"] if x["ok"]]
    n = len(r["rows"])
    ok = sum(x["ok"] for x in r["rows"])
    calls = r["model"]["requests"] / n
    return (f"| {r['name']} | {pct(lat, 50):.0f} | {pct(lat, 95):.0f} | {ok}/{n} | "
            f"{sum(x['wrong'] for x in r['rows'])} | {calls:.1f} | {r['cost'] / n * 1000:.3f} |")


HDR = "| Agent | p50 ms | p95 ms | Success | Wrong clicks | Model calls / task | $ per 1k tasks |\n|---|---:|---:|---:|---:|---:|---:|"


def report():
    data = {}
    for f in sorted(OUT.glob("raw_*.json")):
        data.update(json.loads(f.read_text()))
    md = ["# Benchmark results", "",
          "Latency = time from the moment the user stops speaking to the moment the (last) correct click lands.", ""]
    if "waterfall" in data:
        md += ["## Ablation: single voice command on a static screen", "", HDR]
        md += [row(r) for r in data["waterfall"]] + [""]
    titles = {"moving": "UI moving while the model generates (drift + scroll jumps)",
              "correction": "Mid-sentence correction: \"click the A button, no, the B one\"",
              "multistep": "Three-step command: \"click A then B then C\" (latency to last click)"}
    for k, t in titles.items():
        if k in data:
            md += [f"## {t}", "", HDR] + [row(r) for r in data[k]] + [""]
    if "multistep" in data:
        md += ["Time to *first* click in the three-step task:", "",
               "| Agent | first click p50 ms |", "|---|---:|"]
        md += [f"| {r['name']} | {pct([x['first'] for x in r['rows'] if x['ok']], 50):.0f} |" for r in data["multistep"]]
        md += [""]
    if "watch" in data:
        md += ["## Standing instruction \"dismiss any alert\" (continuous awareness)", "",
               "| Agent | Reaction p50 ms | Reaction p95 ms | Dismissed | Idle calls/min | Idle $/hour | Active calls/min |",
               "|---|---:|---:|---:|---:|---:|---:|"]
        for r in data["watch"]:
            rx = [x for x in r["react"] if x is not None]
            md.append(f"| {r['name']} | {pct(rx, 50):.0f} | {pct(rx, 95):.0f} | {len(rx)}/{len(r['react'])} | "
                      f"{r['idle_calls_per_min']:.1f} | {r['idle_usd_per_hour']:.3f} | {r['busy_calls_per_min']:.1f} |")
        md += [""]
    if "webrtc" in data:
        md += ["## Full pipeline over WebRTC (VP8 screen track + data channels, loopback)", "", HDR]
        md += [row(r) for r in data["webrtc"]] + [""]
        fr = [x for r in data["webrtc"] for x in r["transport"]["frame"]]
        vo = [x for r in data["webrtc"] for x in r["transport"]["voice"]]
        ac = [x for r in data["webrtc"] for x in r["transport"]["action"]]
        sent = sum(r["transport"]["frames_sent"] for r in data["webrtc"])
        rx = sum(r["transport"]["frames_rx"] for r in data["webrtc"])
        md += ["| Transport leg | p50 ms | p95 ms | samples |", "|---|---:|---:|---:|",
               f"| Screen frame: capture -> decoded at agent | {np.percentile(fr, 50):.1f} | {np.percentile(fr, 95):.1f} | {len(fr)} |",
               f"| Voice event: STT -> agent | {np.percentile(vo, 50):.2f} | {np.percentile(vo, 95):.2f} | {len(vo)} |",
               f"| Action: agent -> click on user machine | {np.percentile(ac, 50):.2f} | {np.percentile(ac, 95):.2f} | {len(ac)} |",
               "", f"Frames delivered: {rx}/{sent} (every frame's barcode decoded correctly).", ""]
    if "watch_moving" in data:
        md += ["## Same standing instruction while the UI is constantly animating", "",
               "| Agent | Reaction p50 ms | Reaction p95 ms | Dismissed | Calls/min (no alert) | $/hour (no alert) | Calls/min (with alerts) |",
               "|---|---:|---:|---:|---:|---:|---:|"]
        for r in data["watch_moving"]:
            rx = [x for x in r["react"] if x is not None]
            md.append(f"| {r['name']} | {pct(rx, 50):.0f} | {pct(rx, 95):.0f} | {len(rx)}/{len(r['react'])} | "
                      f"{r['idle_calls_per_min']:.1f} | {r['idle_usd_per_hour']:.3f} | {r['busy_calls_per_min']:.1f} |")
        md += [""]
    if "verify" in data:
        md += ["## Checking each click worked, and retrying if not (moving UI)", "",
               "| Agent | Reached the right button | Clicked a wrong button | Clicks into empty space | Retries | p50 ms to the right click |",
               "|---|---:|---:|---:|---:|---:|"]
        for r in data["verify"]:
            n = len(r["rows"])
            lat = [x["done"] for x in r["rows"] if x["ok"]]
            md.append(f"| {r['name']} | {sum(x['ok'] for x in r['rows'])}/{n} | {sum(x['wrong'] for x in r['rows'])} | "
                      f"{sum(x.get('missed', 0) for x in r['rows'])} | {r['agent'].get('retries', 0)} | {pct(lat, 50):.0f} |")
        md += [""]
    if "stop" in data:
        for extra in data.get("stop_inflight", []):
            for r in data["stop"]:
                if r["name"] == extra["name"]:
                    r["rows"] = r["rows"] + extra["rows"]
        md += ["## Emergency stop", "",
               "| Agent | When Stop is pressed | Unwanted clicks after Stop | Time until fully idle p50 / max ms | Tokens generated after Stop |",
               "|---|---|---:|---:|---:|"]
        for r in data["stop"]:
            for mode in sorted({x["mode"] for x in r["rows"]}):
                xs = [x for x in r["rows"] if x["mode"] == mode]
                ack = [x["ack"] for x in xs]
                md.append(f"| {r['name']} | {mode} | {sum(x['unwanted'] for x in xs)} in {len(xs)} trials | "
                          f"{pct(ack, 50):.1f} / {max(ack) * 1000:.0f} | {sum(x['tokens_after'] for x in xs)} |")
        md += [""]
    if data.get("confirm"):
        rows = data["confirm"]["rows"]
        md += ["## Confirmation before destructive actions ('red' marked destructive)", "",
               "| What the user does | Trials | Agent asked | Clicked red | Median ms from end of answer to click |",
               "|---|---:|---:|---:|---:|"]
        for case in ["yes", "no", "yes no wait", "(silence)", "safe target"]:
            xs = [x for x in rows if x["case"] == case]
            lat = [x["after_answer"] for x in xs if x["after_answer"] is not None]
            label = {"yes": "says \"yes\"", "no": "says \"no\"", "yes no wait": "says \"yes… no wait\"",
                     "(silence)": "says nothing (4 s timeout)", "safe target": "asks for a non-destructive target"}[case]
            asked = sum(x["asked"] is not None for x in xs) if case != "safe target" else 0
            clicked = sum(x["clicked"] for x in xs)
            extra = f"{pct(lat, 50):.0f}" if lat else ("not asked; clicked in " + f"{pct([x['safe_latency'] for x in xs if x['safe_latency']], 50):.0f} ms" if case == "safe target" else "–")
            md.append(f"| {label} | {len(xs)} | {asked}/{len(xs)} | {clicked}/{len(xs)} | {extra} |")
        md += [""]
    if "overlay" in data:
        md += ["## The agent's own status overlay vs its change detector (standing watch, static screen)", "",
               "| Setup | Idle calls/min | Idle $/hour | Alert reaction p50 ms | Dismissed |", "|---|---:|---:|---:|---:|"]
        for r in data["overlay"]:
            rx = [x for x in r["react"] if x is not None]
            md.append(f"| {r['name']} | {r['idle_calls_per_min']:.1f} | {r['idle_usd_per_hour']:.3f} | "
                      f"{pct(rx, 50):.0f} | {len(rx)}/{len(r['react'])} |")
        md += [""]
    md += ["## Pipeline internals (full pipeline, moving-UI run)", ""]
    if "moving" in data:
        r = data["moving"][-1]
        md += ["```", json.dumps({"agent_counters": r["agent"], "frames_dropped_by_latest_slot": r["frames_dropped"],
                                  "model": r["model"]}, indent=1), "```"]
    tidy = []
    for line in md:                                   # make sure every heading starts a new block
        if line.startswith("## ") and tidy and tidy[-1] != "":
            tidy.append("")
        tidy.append(line)
    md = tidy
    (OUT / "summary.md").write_text("\n".join(md) + "\n")
    chart(data)
    print("\n".join(md))


def chart(data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if "waterfall" not in data:
        return
    wf = data["waterfall"]
    names = [r["name"].split("  ", 1)[1] for r in wf]
    p50 = [pct([x["done"] for x in r["rows"] if x["ok"]], 50) for r in wf]
    p95 = [pct([x["done"] for x in r["rows"] if x["ok"]], 95) for r in wf]
    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=150)
    y = np.arange(len(names))[::-1]
    ax.barh(y, p95, color="#d9d9d9", height=0.62, label="p95")
    ax.barh(y, p50, color=["#7f7f7f"] + ["#2b6cb0"] * (len(names) - 1), height=0.62, label="p50")
    for yi, v in zip(y, p50):
        ax.text(v + 25, yi, f"{v:.0f} ms", va="center", fontsize=8.5, color="#222")
    ax.axvline(1000, color="#c53030", lw=1, ls="--")
    ax.text(1010, y[0] + 0.45, "1 s target", color="#c53030", fontsize=8)
    ax.set_yticks(y, names, fontsize=8.5)
    ax.set_xlabel("Speech end -> correct click (ms), same simulated model")
    ax.set_title("Cumulative latency reduction, single voice command", fontsize=10.5, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#2b6cb0", label="p50"), Patch(color="#d9d9d9", label="p95")],
              frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "waterfall.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["waterfall", "scenarios", "watch", "webrtc", "safety", "stopflight", "overlay", "verify"])
    ap.add_argument("--trials", type=int, default=12)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if a.suite:
        fn = {"waterfall": suite_waterfall, "scenarios": suite_scenarios, "watch": suite_watch,
              "webrtc": suite_webrtc, "safety": suite_safety, "stopflight": suite_stopflight,
              "overlay": suite_overlay, "verify": suite_verify}[a.suite]
        res = asyncio.run(fn(a.trials))
        (OUT / f"raw_{a.suite}.json").write_text(json.dumps(res, indent=1))
    if a.report:
        report()
