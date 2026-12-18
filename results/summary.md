# Benchmark results

Latency = time from the moment the user stops speaking to the moment the (last) correct click lands.

## Ablation: single voice command on a static screen

| Agent | p50 ms | p95 ms | Success | Wrong clicks | Model calls / task | $ per 1k tasks |
|---|---:|---:|---:|---:|---:|---:|
| 0  Sequential loop (baseline) | 2530 | 2664 | 12/12 | 0 | 1.0 | 1.046 |
| 1  + concurrent loops, latest-frame slot | 2497 | 2636 | 12/12 | 0 | 1.0 | 1.046 |
| 2  + persistent pre-warmed connection | 2353 | 2446 | 12/12 | 0 | 1.0 | 1.046 |
| 3  + prompt caching (static prefix) | 2134 | 2296 | 12/12 | 0 | 1.0 | 0.633 |
| 4  + frames pre-streamed to session | 1899 | 2001 | 12/12 | 0 | 1.0 | 0.633 |
| 5  + minimal reasoning (actions only) | 1188 | 1277 | 12/12 | 0 | 1.0 | 0.525 |
| 6  + execute commands as they stream | 1184 | 1271 | 12/12 | 0 | 1.0 | 0.525 |
| 7  + speculative inference on STT partials | 317 | 405 | 12/12 | 0 | 1.0 | 0.525 |
| 8  + late-bound coordinates (full pipeline) | 317 | 406 | 12/12 | 0 | 1.0 | 0.525 |

## UI moving while the model generates (drift + scroll jumps)

| Agent | p50 ms | p95 ms | Success | Wrong clicks | Model calls / task | $ per 1k tasks |
|---|---:|---:|---:|---:|---:|---:|
| Sequential | nan | nan | 0/12 | 12 | 1.0 | 1.045 |
| Pipeline, no late binding | 316 | 316 | 1/12 | 11 | 1.0 | 0.526 |
| Pipeline (full) | 327 | 750 | 9/12 | 2 | 1.2 | 0.607 |

## Mid-sentence correction: "click the A button, no, the B one"

| Agent | p50 ms | p95 ms | Success | Wrong clicks | Model calls / task | $ per 1k tasks |
|---|---:|---:|---:|---:|---:|---:|
| Sequential | 2558 | 2613 | 12/12 | 0 | 1.0 | 1.044 |
| Pipeline, speculative exec without commit gate | nan | nan | 0/12 | 12 | 2.0 | 1.013 |
| Pipeline (full) | 301 | 329 | 12/12 | 0 | 2.0 | 1.013 |

## Three-step command: "click A then B then C" (latency to last click)

| Agent | p50 ms | p95 ms | Success | Wrong clicks | Model calls / task | $ per 1k tasks |
|---|---:|---:|---:|---:|---:|---:|
| Sequential | 3829 | 3883 | 8/8 | 0 | 1.0 | 1.229 |
| Pipeline, execute after full response | 798 | 897 | 8/8 | 0 | 3.0 | 1.671 |
| Pipeline (full) | 791 | 895 | 8/8 | 0 | 3.0 | 1.671 |

Time to *first* click in the three-step task:

| Agent | first click p50 ms |
|---|---:|
| Sequential | 3829 |
| Pipeline, execute after full response | 798 |
| Pipeline (full) | 539 |

## Standing instruction "dismiss any alert" (continuous awareness)

| Agent | Reaction p50 ms | Reaction p95 ms | Dismissed | Idle calls/min | Idle $/hour | Active calls/min |
|---|---:|---:|---:|---:|---:|---:|
| Sequential polling loop | 2241 | 2835 | 8/8 | 54.0 | 3.104 | 41.4 |
| Pipeline, no change gate (polls) | 596 | 687 | 8/8 | 204.0 | 5.807 | 189.6 |
| Pipeline (full, change-gated) | 398 | 418 | 8/8 | 3.0 | 0.085 | 46.5 |

## Full pipeline over WebRTC (VP8 screen track + data channels, loopback)

| Agent | p50 ms | p95 ms | Success | Wrong clicks | Model calls / task | $ per 1k tasks |
|---|---:|---:|---:|---:|---:|---:|
| Single voice command, static UI | 317 | 404 | 12/12 | 0 | 1.0 | 0.525 |
| Single voice command, moving UI | 330 | 989 | 9/12 | 2 | 1.2 | 0.647 |
| Mid-sentence correction | 302 | 329 | 12/12 | 0 | 2.0 | 1.013 |

| Transport leg | p50 ms | p95 ms | samples |
|---|---:|---:|---:|
| Screen frame: capture -> decoded at agent | 4.6 | 7.3 | 3397 |
| Voice event: STT -> agent | 0.36 | 0.82 | 264 |
| Action: agent -> click on user machine | 0.33 | 0.72 | 35 |

Frames delivered: 3400/3400 (every frame's barcode decoded correctly).

## Same standing instruction while the UI is constantly animating

| Agent | Reaction p50 ms | Reaction p95 ms | Dismissed | Calls/min (no alert) | $/hour (no alert) | Calls/min (with alerts) |
|---|---:|---:|---:|---:|---:|---:|
| Sequential polling loop | 2262 | 2932 | 8/8 | 54.0 | 3.104 | 41.4 |
| Pipeline, change gate without backoff | 590 | 691 | 8/8 | 204.0 | 5.807 | 189.8 |
| Pipeline (full, adaptive backoff) | 1170 | 2274 | 8/8 | 30.0 | 0.855 | 89.4 |

## Checking each click worked, and retrying if not (moving UI)

| Agent | Reached the right button | Clicked a wrong button | Clicks into empty space | Retries | p50 ms to the right click |
|---|---:|---:|---:|---:|---:|
| Traditional loop | 1/12 | 0 | 11 | 0 | 2582 |
| Pipeline, no check after clicking | 9/12 | 2 | 0 | 0 | 332 |
| Pipeline, checks each click and retries | 9/12 | 2 | 0 | 0 | 334 |

## Emergency stop

| Agent | When Stop is pressed | Unwanted clicks after Stop | Time until fully idle p50 / max ms | Tokens generated after Stop |
|---|---|---:|---:|---:|
| Traditional loop | stop right after the command | 0 in 6 trials | 0.0 / 0 | 0 |
| Traditional loop | stop when the 1st of 3 clicks lands | 12 in 6 trials | 0.0 / 0 | 0 |
| Traditional loop | stop while a model call is running | 0 in 8 trials | 724.2 / 1693 | 266 |
| SkyDrive pipeline | stop right after the command | 0 in 6 trials | 0.0 / 0 | 0 |
| SkyDrive pipeline | stop when the 1st of 3 clicks lands | 0 in 6 trials | 1.1 / 1 | 0 |
| SkyDrive pipeline | stop while a model call is running | 0 in 8 trials | 1.2 / 2 | 0 |

## Confirmation before destructive actions ('red' marked destructive)

| What the user does | Trials | Agent asked | Clicked red | Median ms from end of answer to click |
|---|---:|---:|---:|---:|
| says "yes" | 6 | 6/6 | 6/6 | 251 |
| says "no" | 6 | 6/6 | 0/6 | – |
| says "yes… no wait" | 4 | 4/4 | 0/4 | – |
| says nothing (4 s timeout) | 4 | 4/4 | 0/4 | – |
| asks for a non-destructive target | 4 | 0/4 | 4/4 | not asked; clicked in 294 ms |

## The agent's own status overlay vs its change detector (standing watch, static screen)

| Setup | Idle calls/min | Idle $/hour | Alert reaction p50 ms | Dismissed |
|---|---:|---:|---:|---:|
| No status overlay at all (reference) | 3.0 | 0.085 | 396 | 6/6 |
| Overlay on screen, captured naively | 30.0 | 0.855 | 1145 | 6/6 |
| Overlay masked out of the change gate | 3.0 | 0.085 | 395 | 6/6 |
| Overlay excluded from capture by the OS | 3.0 | 0.085 | 395 | 6/6 |

## Pipeline internals (full pipeline, moving-UI run)

```
{
 "agent_counters": {
  "frames": 1255,
  "inferences": 14,
  "ground_relocated": 11,
  "clicks": 11,
  "dropped_target_lost": 3
 },
 "frames_dropped_by_latest_slot": 1228,
 "model": {
  "requests": 14,
  "cancelled": 0,
  "in_tokens": 12630,
  "cached_tokens": 19500,
  "out_tokens": 175
 }
}
```
