"""Short live runs: the pipeline must beat the baseline and never act on a corrected instruction."""
import asyncio
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench  # noqa: E402
from skydrive.agents import Flags  # noqa: E402
from skydrive.webrtc import BITS, STRIP, _read_stamp, _stamp  # noqa: E402


def test_webrtc_frame_stamp_roundtrip():
    canvas = np.zeros((STRIP + 10, 640), np.uint8)
    for n in (0, 1, 12345, (1 << BITS) - 1):
        _stamp(canvas, n)
        assert _read_stamp(canvas[:STRIP]) == n


def test_pipeline_is_fast_and_safe():
    async def run():
        seq = await bench.run_voice("seq", bench.make("seq"), bench.u_single, 2)
        pipe = await bench.run_voice("pipe", bench.make("pipe", Flags()), bench.u_single, 3)
        corr = await bench.run_voice("corr", bench.make("pipe", Flags()), bench.u_correction, 3, seed=31)
        return seq, pipe, corr
    seq, pipe, corr = asyncio.run(run())
    assert all(r["ok"] for r in pipe["rows"] + corr["rows"])
    assert max(r["done"] for r in pipe["rows"]) < 1.0              # the <1 s target
    assert min(r["done"] for r in seq["rows"]) > 2 * max(r["done"] for r in pipe["rows"])
    assert sum(r["wrong"] for r in corr["rows"]) == 0
