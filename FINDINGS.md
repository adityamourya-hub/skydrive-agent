# Findings

Short version: **you can get a computer-use agent from ~2.5 s to ~0.3 s without changing the model.** But most of the gain doesn't come from where I expected. Networking tricks are worth about 600 ms. The real wins are not waiting for the user to finish talking, and not letting the model narrate.

Every number below is from `results/` and you can reproduce it with `bench.py`. Latency means the time from when the user stops talking (or the alert appears) to when the correct click lands. 12 trials per row unless noted.

## 1. Where the 2.2 seconds went

I started from the textbook loop and switched optimisations on one at a time:

![waterfall](results/waterfall.png)

| Step | p50 | saved |
|---|---:|---:|
| Traditional loop | 2,530 ms | |
| Run the four loops concurrently | 2,497 ms | 33 ms |
| Keep the connection warm | 2,353 ms | 144 ms |
| Prompt caching (static prefix first) | 2,134 ms | 219 ms |
| Stream frames to the session ahead of time | 1,899 ms | 235 ms |
| Model outputs actions only, no reasoning | 1,188 ms | **711 ms** |
| Execute each command as soon as it's streamed | 1,184 ms | 4 ms* |
| Start inferring on partial speech | **317 ms** | **867 ms** |
| Re-ground coordinates on the newest frame | 317 ms | 0 ms** |

\* Streaming execution matters for multi-step commands. On "click A then B then C", the first click lands at 539 ms instead of 798 ms.
\*\* Re-grounding is about correctness, not speed. See section 3.

**Things that surprised me:**

- **Concurrency by itself does almost nothing** (−33 ms). Running loops in parallel isn't the win. What it gives you is the *ability* to start the model before the user finishes, and to throw away stale work safely. Every big gain depends on it, but none of them is it.
- **The model's "thinking out loud" cost more than the whole network stack.** A ReAct-style "Thought: … Action: …" response is ~75 tokens before the click, which is 700 ms at 100 tok/s. Connection reuse, caching and pre-uploading combined saved less than that.
- **The fastest model call is one that finishes before you need it.** With speculation, the model has usually answered before the user's sentence ends. What's left of the 317 ms is mostly a 250 ms safety pause I added on purpose (section 2). In other words, the remaining latency is a choice, not a cost.

## 2. Changing your mind mid-sentence

"Click the red button… no, the green one", with a natural 200 ms hesitation before "no".

| | p50 | correct | wrong clicks |
|---|---:|---:|---:|
| Traditional loop | 2,558 ms | 12/12 | 0 |
| Pipeline, acts on partial speech immediately | – | **0/12** | 12 |
| Pipeline, thinks on partials but acts only after a 250 ms pause | **301 ms** | **12/12** | 0 |

This was the most important design decision in the project. Speculation is great for *thinking* and dangerous for *acting*. The naive version is fast and wrong every time: it clicks red before "no" even arrives. So I split the two. The model runs on every meaningful partial, and each new meaning gets an epoch number that cancels the old call and voids its queued actions. Clicking waits for the voice-activity detector to hear a 250 ms pause. The traditional loop is safe because it waits 800 ms for the final transcript. The pipeline is just as safe while waiting less than a third of that.

Trade-off I'm aware of: if you pause for longer than 250 ms *before* correcting yourself, it will act on what you said first. A real product should make the window adaptive, or let only reversible actions go out speculatively.

## 3. The screen moving while the model is generating

Buttons drifting at 80–160 px/s, with a scroll jump every 0.5–1 s. That's harsher than most real UIs, on purpose.

| | hits | wrong clicks |
|---|---:|---:|
| Traditional loop | 0/12 | 12 |
| Pipeline, clicks the coordinates the model gave | 1/12 | 11 |
| Pipeline, re-finds the target in the newest frame first | **9/12** | 2 |

Even at 300 ms, the coordinates are already stale. The fix is late binding. Each action carries the pixel patch the model was looking at, and right before clicking, the executor re-finds it in the current frame (NCC template match, about 1 ms). If it's not there (covered or gone), the action is dropped and the model is asked again.

The same mechanism quietly fixed something else. When I disabled the change gate, two overlapping model calls both said "click OK". The second click found the popup already gone and was dropped instead of clicking empty space. 7 duplicate clicks were prevented in that run.

## 4. Staying aware without burning credits

Standing instruction: "dismiss any alert". 8 alerts at random times, plus a quiet period with nothing happening.

**Static screen:**

| | reaction p50 | calls/min while idle | $/hour idle |
|---|---:|---:|---:|
| Traditional loop (polls forever) | 2,241 ms | 54 | $3.10 |
| Pipeline, polling | 596 ms | 204 | $5.81 |
| Pipeline, wakes only when pixels change | **398 ms** | **3** | **$0.09** |

**Constantly animating screen** (the honest stress test):

| | reaction p50 | calls/min, no alerts | $/hour |
|---|---:|---:|---:|
| Traditional loop | 2,262 ms | 54 | $3.10 |
| Change gate alone (every frame "changed") | 590 ms | 204 | $5.81 |
| Change gate + adaptive backoff | 1,170 ms | **30** | **$0.86** |

I only found the second problem because of the demo video. As soon as the UI started moving, my "cheap" agent was calling the model ~3 times a second for nothing. Pixel change is a bad signal on an animated screen. The backoff fixes the bill: each fruitless watch call doubles the gap before the next one (up to 2 s), and any action or a calm screen resets it. It costs reaction time, 590 → 1,170 ms, still twice as fast as the traditional loop. When alerts do fire on a moving screen, calls go up to 89/min, because each alert resets the backoff. Voice commands are never throttled.

What I'd do next: replace raw pixel diff with something that understands *new content* vs *things moving*. Motion-compensated diff, or a tiny on-device classifier that recognises "a dialog appeared".

## 5. Does WebRTC eat the gains?

I ran the full pipeline over a real WebRTC connection (aiortc): screen as a VP8 video track, voice events on one data channel, clicks coming back on another. Every frame carries an 8-px barcode so the agent can measure exactly how old it is.

| Leg | p50 | p95 |
|---|---:|---:|
| Screen frame: capture → decoded at the agent | 4.6 ms | 7.3 ms |
| Voice event → agent | 0.36 ms | 0.82 ms |
| Click → back on the user's machine | 0.33 ms | 0.72 ms |

3,400 of 3,400 frames arrived with readable stamps. End-to-end over WebRTC: **317 ms** (static), **330 ms** (moving, 9/12), **302 ms** (correction, 12/12). Identical to running in-process. This is loopback, so a real deployment adds its network round trip on top. The encode, decode and jitter-buffer cost itself is negligible. I raised the VP8 bitrate floor to 1 Mbit/s, because screen text at webcam bitrates turns to mush and breaks re-grounding.

## Bugs I hit along the way (and what they taught me)

- **The re-grounder clicked the wrong button.** My first button graphics all had a big dark label box in the middle, so they looked alike to template matching (cross-similarity up to 0.84). I made each control visually distinct and raised the match threshold to 0.8. I also added a second, tighter patch for when the first one includes part of an overlapping control. Lesson: late binding is only as good as the target's visual uniqueness. Real UIs with identical "OK" buttons need an accessibility-tree ID as well as pixels.
- **The watcher never woke up.** With the change gate off, nothing kicked the loop at startup, so it sat idle until the 20 s heartbeat. The benchmark caught it because idle calls/min came out at 12 instead of ~200.
- **The demo made a scene look "missed" when it was just slow.** The traditional loop clicked the right button, three seconds later, during the next scene. Measuring by "first correct click after the command" instead of "inside this scene's window" fixed the scoring.
- **Animated screens blew up the cost** (section 4).

## What's simulated, and what that means for these numbers

The screen, speech recogniser and model are simulated (`skydrive/config.py` has every assumption), so the same experiment runs identically every time and both agents face the exact same model. The model's perception is perfect, so the success rates measure how well the *architecture* handles races, not how accurate a model is. The latency model is in line with fast hosted multimodal APIs, but your provider will differ. Swap in your numbers and rerun. `live.py` + `skydrive/real_io.py` run the same agent against a real screen and the OpenAI API; I haven't benchmarked that path.

## Related work: DeskDive

[DeskDive](https://github.com/lymvista/DeskDive) (lymvista, MIT/Apache-2.0) is a mature open-source Rust take on the same problem. It's worth comparing because it attacks a *different* part of the latency. DeskDive makes the local side very fast: its README reports 5.74 ms p50 1080p capture, a 10.74 ms emergency-stop ack, and 49 ms/step desktop control loops, including local GPU models. This project assumes a remote model with second-scale turns, and hides that latency with concurrency and speculation instead. The two are complementary. Their numbers come from real desktops and different models, so they aren't directly comparable to my simulated ones. I didn't use any of its code. Ideas from it I'd borrow next, with credit: excluding the agent's own HUD from capture frames, an instant physical-takeover stop, and a local confirm gate before destructive actions.

## If I had another week

1. Run `live.py` against two or three real models and compare simulated vs measured TTFT.
2. Extend speculation instead of restarting it. "Click A then B" currently re-runs inference when "B" arrives. Keeping the A-part would make multi-step commands as cheap as single ones (right now they cost 36% more).
3. Make the commit window adaptive to the speaker, and mark actions as reversible or not.
4. Ground on accessibility-tree element IDs and use pixels only as the fallback.
5. A content-aware change gate (section 4).
