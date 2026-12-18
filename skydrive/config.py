"""Latency, token and price assumptions.

Every number here is an *assumption* modelled on published figures for fast
hosted multimodal APIs (GPT-4.1-mini / GPT-4o-class, Gemini Flash-class) and a
normal home/office uplink. Tune them to your provider: the benchmark measures
how much of the end-to-end latency is *architecture* rather than *model*,
and the model-side numbers are identical for every agent.
"""
from dataclasses import dataclass


@dataclass
class LatencyProfile:
    rtt: float = 0.050              # client <-> API round trip
    conn_setup: float = 0.130       # TCP + TLS 1.3 (2 RTT) + HTTP/auth setup on a cold connection
    upload_png: float = 0.240       # 1080p PNG screenshot (~1.2 MB) over a ~40 Mbit/s uplink
    capture: float = 0.030          # grab + PNG-encode a screenshot on the client
    server_overhead: float = 0.040  # gateway, auth, queueing
    prefill_tps: float = 6000.0     # uncached input tokens per second
    cached_speedup: float = 10.0    # cached prefix tokens are this much cheaper to prefill
    decode_tps: float = 100.0       # output tokens per second
    jitter: float = 0.15            # lognormal sigma applied to every stage


@dataclass
class TokenCounts:
    system: int = 1500   # system prompt + action schema (static -> cacheable prefix)
    image: int = 765     # one screenshot (high-detail tile budget)
    intent: int = 30     # transcript + standing instruction


@dataclass
class Prices:            # USD per 1M tokens
    input: float = 0.40
    cached: float = 0.10
    output: float = 1.60


@dataclass
class SpeechProfile:
    word_dur: float = 0.22    # time to speak one word
    stt_lag: float = 0.15     # streaming STT partial arrives this long after the word is spoken
    vad_gap: float = 0.25     # VAD declares "user paused" after this much silence
    endpoint: float = 0.70    # STT end-of-utterance endpointing silence
    final_proc: float = 0.10  # time to produce the final transcript after endpointing
