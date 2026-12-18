# SkyDrive Agent

**A computer-use agent that watches your screen, listens while you talk, and clicks in ~300 ms. The traditional screenshot-then-ask loop takes ~2.5 s with the same model.**

![demo](demo/skydrive_demo.gif)

*Same model, same script, same screen. Left: the textbook loop. Right: this repo. ([MP4](demo/skydrive_demo.mp4))*

### ▶ [Try it in your browser](https://raw.githack.com/adityamourya-hub/skydrive-agent/gh-pages/index.html), nothing to install

Type or **speak** a command ("click the red button… no, the green one"), make the UI move, spawn alerts, and change the model's speed with sliders. Both agents race live, side by side, with the same model. The page is a JavaScript port of the Python agents in [`docs/index.html`](docs/index.html).

This is my answer to the SkyDrive challenge. Build an agent that sees, listens and acts in under a second. Benchmark it against the traditional approach. Don't touch the model.

| | Traditional loop | SkyDrive pipeline |
|---|---:|---:|
| Voice command → correct click (p50) | 2,530 ms | **317 ms** |
| "Click red… no, the green one" | 2,558 ms | **301 ms**, 0 wrong clicks |
| Target moving while the model thinks | 0 / 12 hits | **9 / 12** |
| Alert pops up → dismissed | 2,241 ms | **398 ms** |
| Cost of staying aware on an idle screen | 54 calls/min | **3 calls/min** |
| Same pipeline over real WebRTC | – | 317 ms (transport adds ~5 ms) |
| Stop pressed while the model is mid-call | busy 724 ms more, 266 tokens wasted | **idle in 1 ms, 0 tokens** |
| Destructive action, user says "no" / "yes… no wait" | – | **0 / 10 clicked** (asks first) |

Full numbers and what I learned building it are in **[FINDINGS.md](FINDINGS.md)**.

---

## The idea in one picture

The traditional agent does one thing at a time. While the model is thinking, nobody is looking at the screen. While you're talking, nobody is thinking. I split it into four loops that never wait on each other:

```mermaid
flowchart LR
    S[Screen 30 FPS] -->|WebRTC video| O(observe)
    M[Mic / STT partials] -->|data channel| L(listen)
    O -->|newest frame only| F[(latest frame)]
    O -->|pixels changed?| W{{wake}}
    L -->|meaning changed? new epoch| I[(intent + epoch)]
    I --> W
    W --> INF(infer: one stream in flight, cancelled when the epoch moves on)
    F --> INF
    INF -->|each JSON command as soon as it closes| Q[(actions)]
    Q --> E(execute)
    I -.->|stale epoch? not committed yet?| E
    F -.->|re-find target in the newest frame| E
    E -->|click| S
```

## The four hard parts from the brief, and what I did about each

**1. Screen at 30 FPS, model at 2 FPS.** I never queue frames. The screen writes into a single slot that keeps only the newest frame. Whenever the model is free, it reads the current screen, not one from a second ago. A 10 µs thumbnail diff decides whether a frame is worth anything. In practice 98% of frames are thrown away, and that's the point.

**2. The UI moves while the model is still writing coordinates.** The model's coordinates describe a frame that's already old. So every action carries the patch of pixels the model was looking at. Right before clicking, the executor finds that patch again in the *current* frame (about 1 ms of OpenCV) and clicks where it is now. If the target is covered or gone, the click is dropped and the model looks again. That's what takes the moving-UI hit rate from 1/12 to 9/12.

**3. I change my mind mid-sentence.** Every streaming-STT partial is parsed locally. When the *meaning* changes ("red" → "no, the…" → "green"), the intent gets a new epoch number. A new epoch cancels the model call that's in flight and voids any queued action from the old one. The model starts working while I'm still talking. It is only allowed to *act* after a 250 ms pause. Without that pause rule, it clicked the wrong button 12 times out of 12.

**Brakes, as well as speed.** Stop (button, Esc, or saying "stop") cancels the model call and the action queue in about 1 ms. Destructive targets need a spoken or clicked "yes". The agent's own status overlay is kept out of what it captures, because otherwise it reacts to its own spinner and burns 10× the calls. See [FINDINGS §6](FINDINGS.md#6-brakes-stop-confirm-and-not-watching-yourself).

**Did the click work?** After each click the agent checks the next frames for the expected effect (button pressed, dialog gone), and re-plans and retries if it doesn't see one. It catches clicks that slip or do nothing. It can't catch a mistake that was already in the model's view, which is why I'd add accessibility-tree checks next ([FINDINGS §7](FINDINGS.md#7-checking-each-click-worked-and-where-that-falls-short)).

**4. Staying aware without burning money.** No change on screen and nobody talking means no model calls. A standing order like "dismiss any alert" only wakes the model when the pixels meaningfully change. On animated screens, where pixels change constantly, an adaptive backoff stops it from calling the model 200 times a minute.

And from the "you could use" list:

| Suggestion | Where it is |
|---|---|
| WebRTC for screen and audio | `skydrive/webrtc.py`: VP8 screen track plus voice and action data channels (aiortc). Benchmarked: 4.6 ms glass-to-agent. |
| Persistent connections + prompt caching | Pre-warmed session, static prompt prefix first. Ablated separately: −144 ms and −219 ms. |
| Fast model, minimal reasoning | Actions-only output, no "Thought: …". The second-biggest win: −711 ms. |
| Drop stale frames, always consume the latest | `LatestSlot` in `skydrive/core.py` |
| Execute as soon as a command is fully streamed | `CommandParser` emits each JSON object the moment its brace closes. The first of three clicks lands 260 ms earlier. |

## Run it

```bash
pip install -r requirements.txt
pytest -q                               # core pieces: parsing, epochs, back-pressure, re-grounding
python demo.py                          # records both agents live, writes demo/skydrive_demo.mp4 (~45 s)
python bench.py --suite waterfall       # one optimisation at a time (~5 min)
python bench.py --suite scenarios       # moving UI, corrections, multi-step (~6 min)
python bench.py --suite watch           # standing instructions, static + animated screens (~5 min)
python bench.py --suite webrtc          # full pipeline over a real WebRTC link (~3 min)
python bench.py --suite safety          # stop, confirmation, overlay (~6 min)
python bench.py --suite stopflight      # stop while a model call is running (~1 min)
python bench.py --suite verify          # post-click check and retry on a moving UI (~2 min)
python bench.py --report                # -> results/summary.md + results/waterfall.png
```

**On your own machine (experimental).** `live.py` runs the same agent against your real screen and a real OpenAI model, with typed input standing in for the microphone. It needs a display, an API key and permission to move your mouse, so it isn't part of CI and I haven't benchmarked it.

To benchmark fairly and repeatably, I simulate three things. **Everything else is real code running on a real clock.**

- **The screen** is a 640×360 desktop rendered at 30 FPS, with buttons that can drift and scroll-jump, and popups.
- **Speech** is a streaming STT that emits partials 150 ms after each word, a pause signal at 250 ms, and a final transcript at 800 ms.
- **The model** has realistic connection setup, upload, cached vs. uncached prefill, 100 tok/s decoding, and one request at a time. All numbers live in `skydrive/config.py`. Its perception is perfect, but it only knows the frame it was given, so its coordinates go stale exactly like a real model's.

Both agents get the identical model, so every millisecond of difference is architecture. The concurrency, cancellation, back-pressure, OpenCV re-grounding and WebRTC transport are all real.

## Layout

```
skydrive/core.py         LatestSlot, intent epochs, streaming command parser, re-grounding
skydrive/agents.py       SequentialAgent (baseline) and PipelinedAgent (every optimisation is a flag)
skydrive/webrtc.py       real WebRTC transport: screen video + voice/action data channels
skydrive/sim_*.py        simulated desktop, speech and model
skydrive/real_io.py      adapters for a real screen, mouse and OpenAI streaming model
bench.py                 all benchmarks + report
demo.py                  the side-by-side video above
docs/index.html          the live browser demo (GitHub Pages)
results/                 raw JSON of every run, summary.md, waterfall.png
```
