"""Run the pipeline on your real screen with a real model (experimental).

    pip install mss pyautogui openai "httpx[http2]"
    export OPENAI_API_KEY=...
    python live.py --model gpt-4.1-mini

Type an instruction and press Enter. Each word is fed to the agent as a streaming
STT partial (so speculative inference kicks in), then a commit and a final - the
same events a real streaming STT (Deepgram, OpenAI realtime transcription,
whisper-streaming) would emit. Swap `typed_speech` for your STT and nothing
else changes.

This path is NOT exercised by the benchmark or CI: it needs a display, an API key
and permission to move your mouse. It WILL click on your screen.
"""
from __future__ import annotations

import argparse
import asyncio
import sys

from skydrive.agents import Flags, PipelinedAgent
from skydrive.core import now
from skydrive.real_io import OpenAIStreamModel, OSExecutor, ScreenSource
from skydrive.sim_speech import SpeechEvent


async def typed_speech(agent, word_gap: float = 0.15):
    loop = asyncio.get_running_loop()
    while True:
        line = (await loop.run_in_executor(None, sys.stdin.readline)).strip()
        if not line:
            continue
        words = line.split()
        for i in range(len(words)):
            agent.on_speech(SpeechEvent("partial", " ".join(words[:i + 1]), now()))
            await asyncio.sleep(word_gap)
        agent.on_speech(SpeechEvent("commit", line, now()))
        agent.on_speech(SpeechEvent("final", line, now()))


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt-4.1-mini")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--scale", type=float, default=0.5, help="downscale before sending to the model")
    ap.add_argument("--watch", default=None, help='optional standing instruction, e.g. "dismiss cookie banners"')
    a = ap.parse_args()

    screen = ScreenSource(fps=a.fps, scale=a.scale)
    model = OpenAIStreamModel(a.model)
    agent = PipelinedAgent(OSExecutor(scale=a.scale), model, Flags(), standing=a.watch)
    screen.subscribers.append(agent.on_frame)
    tasks = [asyncio.create_task(screen.run())]
    await agent.warmup()
    tasks += agent.start()
    print("ready - type an instruction and press Enter (Ctrl+C to quit)")
    await typed_speech(agent)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
