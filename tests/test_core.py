import asyncio

from skydrive.core import CommandParser, Grounder, IntentTracker, LatestSlot, parse_intent
from skydrive.sim_desktop import BH, BW, Desktop


def test_parse_intent_corrections_and_sequences():
    assert parse_intent("click the red button") == ("red",)
    assert parse_intent("click the red button no the") == ()
    assert parse_intent("click the red button no the green one") == ("green",)
    assert parse_intent("click red then blue then green") == ("red", "blue", "green")


def test_command_parser_streams_objects_and_skips_prose():
    p, got = CommandParser(), []
    text = 'Thought: hmm {"a": "x}y"}\nAction: {"op":"click","x":1,"y":2}\n{"op":"wa'
    for i in range(0, len(text), 3):
        got += p.feed(text[i:i + 3])
    assert got == [{"a": "x}y"}, {"op": "click", "x": 1, "y": 2}]
    assert p.feed('it"}') == [{"op": "wait"}]


def test_latest_slot_counts_drops():
    s = LatestSlot()
    for i in range(30):
        s.put(i)
    assert s.get() == 29 and s.dropped == 29


def test_intent_epochs():
    async def run():
        it = IntentTracker()
        assert it.update("click") is False
        assert it.update("click the red") is True and it.epoch == 1
        assert it.update("click the red button") is False
        assert it.update("click the red button no") is True and it.epoch == 2
    asyncio.run(run())


def test_grounder_relocates_and_detects_occlusion():
    d = Desktop(seed=3)
    before = d.render()
    e = d.els["blue"]
    cx, cy = int(e.x + BW / 2), int(e.y + BH / 2)
    e.x += 70; e.y += 35                                  # UI moved after the model looked
    after = d.render()
    x, y, how = Grounder().resolve(before, cx, cy, after)
    assert how == "relocated" and abs(x - (cx + 70)) <= 2 and abs(y - (cy + 35)) <= 2
    assert d.click(x, y) == "blue"
    d.popup = {"x": int(e.x) - 40, "y": int(e.y) - 30}      # target now covered by a dialog
    assert Grounder().resolve(before, cx, cy, d.render()) is None


def test_grounder_never_confuses_buttons():
    g = Grounder()
    for seed in range(20):
        d = Desktop(seed=seed)
        before = d.render()
        for c, e in d.els.items():
            cx, cy = int(e.x + BW / 2), int(e.y + BH / 2)
        d.reshuffle()
        after = d.render()
        d2 = Desktop(seed=seed)
        for c, e in d2.els.items():
            r = g.resolve(before, int(e.x + BW / 2), int(e.y + BH / 2), after)
            if r is not None:
                assert d.click(r[0], r[1]) == c
