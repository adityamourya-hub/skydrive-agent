"""Side-by-side demo: the traditional loop vs the SkyDrive pipeline on the exact same script.

    python demo.py                 # records both agents live (~40 s), writes demo/skydrive_demo.mp4 + .gif

Script (same seed, same timings for both agents; a standing instruction "dismiss any alert" is on throughout):
  0:01  "click the blue button"
  0:05  "click the red button ... no, the green one"
  0:10  an alert pops up
  0:13  the UI starts moving, then "click the yellow button"
"""
from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from skydrive.agents import Flags, PipelinedAgent, SequentialAgent
from skydrive.config import SpeechProfile
from skydrive.core import now
from skydrive.sim_desktop import Desktop
from skydrive.sim_model import SimVLM
from skydrive.sim_speech import speak

OUT = Path(__file__).parent / "demo"
FPS, END = 30, 19.0
STANDING = "Dismiss any alert dialog by clicking OK."
SCRIPT = [  # (at, kind, words, pauses, expected, title)
    (1.0, "say", ["click", "the", "blue", "button"], {}, ["blue"], "1 · Voice command"),
    (5.0, "say", ["click", "the", "red", "button", "no", "the", "green", "one"], {3: 0.2}, ["green"],
     "2 · Changing my mind mid-sentence"),
    (10.0, "popup", None, None, ["popup_ok"], "3 · An alert pops up (standing order: dismiss alerts)"),
    (13.0, "move", None, None, [], "4 · UI starts moving"),
    (13.6, "say", ["click", "the", "yellow", "button"], {}, ["yellow"], "4 · Click a target that is moving"),
]


async def record(kind: str) -> dict:
    desk, model = Desktop(seed=4), SimVLM(seed=4)
    agent = (SequentialAgent(desk, model, STANDING) if kind == "seq"
             else PipelinedAgent(desk, model, Flags(), STANDING))
    frames, speech = [], []
    desk.subscribers += [agent.on_frame, lambda fr: frames.append((fr.t, fr.img))]
    sinks = [agent.on_speech, lambda ev: speech.append((ev.t, ev.kind, ev.text))]
    tasks = [asyncio.create_task(desk.run()), *agent.start()]
    await agent.warmup()
    await asyncio.sleep(0.5)
    t0 = now()
    segs, talk = [], []
    for at, k, words, pauses, expected, title in SCRIPT:
        await asyncio.sleep(max(0.0, t0 + at - now()))
        seg = dict(start=now(), title=title, expected=expected, ref=None, kind=k)
        segs.append(seg)
        if k == "say":
            async def _say(seg=seg, words=words, pauses=pauses):
                seg["ref"] = await speak(words, sinks, SpeechProfile(), pauses)
            talk.append(asyncio.create_task(_say()))
        elif k == "popup":
            desk.spawn_popup()
            seg["popup"] = desk.popup
        elif k == "move":
            seg["calls_before"] = model.stats["requests"]
            desk.motion = "moving"
            desk.reshuffle()
    await asyncio.sleep(max(0.0, t0 + END - now()))
    for s in segs:
        if s["kind"] == "popup":
            s["ref"] = s["popup"]["t_visible"]
    for t in tasks + talk:
        t.cancel()
    await asyncio.gather(*tasks, *talk, return_exceptions=True)
    calls_static = next(s["calls_before"] for s in segs if s["kind"] == "move")
    return dict(t0=t0, frames=frames, speech=speech, segs=segs, clicks=list(desk.clicks),
                calls=model.stats["requests"], calls_static=calls_static, cost=model.cost_usd())


# ------------------------------------------------------------------------------------------ rendering
def _font(size: int, bold: bool = False):
    for p in ([f"/usr/share/fonts/opentype/inter/Inter-{'SemiBold' if bold else 'Regular'}.otf",
               f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if bold else ''}.ttf"]):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


F_H, F_T, F_B, F_S = _font(22, True), _font(17, True), _font(15), _font(13)
W, H = 1320, 540
PX = [(10, 100), (670, 100)]
GREEN, RED, AMBER, INK, MUTED = (34, 160, 90), (210, 60, 50), (200, 140, 20), (25, 28, 33), (110, 115, 125)


def _seg_at(segs, t):
    cur = None
    for s in segs:
        if s["start"] <= t and s["kind"] != "move":
            cur = s
    return cur


def _annotate(run):
    """Outcome per scene: the first click on its target after it started (even if that lands late,
    during a later scene), or the first wrong click made while the scene was active."""
    segs = [s for s in run["segs"] if s["kind"] != "move"]
    all_expected = {h for s in segs for h in s["expected"]}
    for i, s in enumerate(segs):
        end = segs[i + 1]["start"] if i + 1 < len(segs) else float("inf")
        ok = next(((t, h) for (t, x, y, h) in run["clicks"] if t >= s["start"] and h in s["expected"]), None)
        wrong = next(((t, h) for (t, x, y, h) in run["clicks"]
                      if s["start"] <= t < min(end, ok[0] if ok else end) and h not in all_expected), None)
        s["outcome"] = ("wrong", *wrong) if wrong else (("ok", *ok) if ok else None)
    return run


def _panel(run, t_abs):
    fr = None
    for (t, img) in run["frames"]:
        if t > t_abs:
            break
        fr = img
    rgb = cv2.cvtColor(fr if fr is not None else run["frames"][0][1], cv2.COLOR_GRAY2RGB)
    for (t, x, y, hit) in run["clicks"]:
        age = t_abs - t
        if 0 <= age < 0.8:
            ok = any(hit in sg["expected"] for sg in run["segs"])
            col = GREEN if ok else RED
            r = int(8 + 40 * age)
            a = 1 - age / 0.8
            ov = rgb.copy()
            cv2.circle(ov, (x, y), r, col, 3, cv2.LINE_AA)
            cv2.circle(ov, (x, y), 5, col, -1, cv2.LINE_AA)
            rgb = cv2.addWeighted(ov, a, rgb, 1 - a, 0)
    return rgb


def _caption(run, t_abs):
    last = None
    for (t, k, text) in run["speech"]:
        if t <= t_abs:
            last = (t, k, text)
    if last and t_abs - last[0] < 1.6:
        return last[2]
    return None


def render(seq, pipe):
    OUT.mkdir(exist_ok=True)
    mp4 = OUT / "skydrive_demo.mp4"
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
                           "-crf", "22", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(mp4)],
                          stdin=subprocess.PIPE)
    runs = [("Traditional loop", "screenshot → wait for model → act", seq),
            ("SkyDrive pipeline", "observe · listen · infer · execute, all concurrent", pipe)]
    n = int(END * FPS)
    for i in range(n + FPS * 4):
        t_rel = min(i / FPS, END - 0.01)
        img = Image.new("RGB", (W, H), (246, 247, 249))
        d = ImageDraw.Draw(img)
        seg_title = _seg_at(pipe["segs"], pipe["t0"] + t_rel)
        d.text((14, 14), seg_title["title"] if seg_title else "Same model · same script · same screen",
               font=F_H, fill=INK)
        d.text((W - 14, 18), f"t = {t_rel:4.1f} s", font=F_B, fill=MUTED, anchor="ra")
        for (title, sub, run), (px, py) in zip(runs, PX):
            t_abs = run["t0"] + t_rel
            d.text((px, py - 42), title, font=F_T, fill=INK)
            d.text((px, py - 20), sub, font=F_S, fill=MUTED)
            img.paste(Image.fromarray(_panel(run, t_abs)), (px, py))
            cap = _caption(run, t_abs)
            if cap:
                d.rounded_rectangle((px + 8, py + 318, px + 632, py + 352), 8, fill=(20, 22, 26))
                d.text((px + 20, py + 325), f"you: \u201c{cap}\u201d",
                       font=F_B, fill=(255, 255, 255))
            s = _seg_at(run["segs"], t_abs)
            by = py + 372
            if s and s.get("ref") is not None and t_abs >= s["ref"]:
                o = s.get("outcome")
                what = "after you stopped talking" if s["kind"] == "say" else "after the alert appeared"
                if o and o[1] <= t_abs:
                    if o[0] == "ok":
                        d.text((px, by), f"✓ done in {(o[1] - s['ref']) * 1000:.0f} ms {what}", font=F_T, fill=GREEN)
                    else:
                        d.text((px, by), f"✗ clicked the wrong thing ({o[2] or 'empty space'})", font=F_T, fill=RED)
                else:
                    d.text((px, by), f"… still working  {(t_abs - s['ref']) * 1000:5.0f} ms", font=F_T, fill=AMBER)
            elif s and s["kind"] == "say":
                d.text((px, by), "listening…", font=F_T, fill=MUTED)
        if i >= n:                                   # end card
            ov = Image.new("RGBA", (W, H), (246, 247, 249, 250))
            img = Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB")
            d = ImageDraw.Draw(img)
            d.text((W // 2, 40), "Same model. Same script. Only the architecture changed.", font=F_H, fill=INK,
                   anchor="ma")
            rows = [s for s in pipe["segs"] if s["kind"] != "move"]
            y = 110
            d.text((830, y), "Traditional loop", font=F_T, fill=INK, anchor="ma")
            d.text((1080, y), "SkyDrive pipeline", font=F_T, fill=INK, anchor="ma")
            y += 40
            sseq = [s for s in seq["segs"] if s["kind"] != "move"]
            for a, b in zip(sseq, rows):
                d.text((40, y), b["title"][4:], font=F_B, fill=INK)
                for s, x in ((a, 830), (b, 1080)):
                    o = s.get("outcome")
                    if o and o[0] == "ok":
                        d.text((x, y), f"{(o[1] - s['ref']) * 1000:.0f} ms", font=F_T, fill=GREEN, anchor="ma")
                    elif o:
                        d.text((x, y), "wrong click", font=F_T, fill=RED, anchor="ma")
                    else:
                        d.text((x, y), "missed", font=F_T, fill=RED, anchor="ma")
                y += 44
            d.text((40, y + 20), f"Model calls while the screen was static (0–13 s):   traditional {seq['calls_static']}"
                                 f"   ·   pipeline {pipe['calls_static']}       (idle benchmark: 54 vs 3 calls/min)",
                   font=F_B, fill=MUTED)
            d.text((40, y + 48), "Simulated screen, speech and model latency (same profile for both). "
                                 "github.com/adityamourya-hub/skydrive-agent", font=F_S, fill=MUTED)
        ff.stdin.write(np.asarray(img).tobytes())
    ff.stdin.close()
    ff.wait()
    gif = OUT / "skydrive_demo.gif"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp4), "-vf",
                    "fps=12,scale=880:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=bayer:bayer_scale=4",
                    str(gif)], check=True)
    return mp4, gif


async def main():
    print("recording traditional loop…")
    seq = _annotate(await record("seq"))
    print("recording SkyDrive pipeline…")
    pipe = _annotate(await record("pipe"))
    for name, run in (("traditional", seq), ("pipeline", pipe)):
        for s in run["segs"]:
            if s["kind"] != "move":
                o = s.get("outcome")
                ms = f"{(o[1] - s['ref']) * 1000:.0f} ms" if o and o[0] == "ok" else (o[0] if o else "missed")
                print(f"  {name:<12} {s['title']:<58} {ms}")
        print(f"  {name:<12} model calls: {run['calls']} total, {run['calls_static']} before the UI started moving")
    mp4, gif = render(seq, pipe)
    print("wrote", mp4, gif)


if __name__ == "__main__":
    asyncio.run(main())
