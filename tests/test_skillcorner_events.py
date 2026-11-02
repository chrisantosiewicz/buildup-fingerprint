"""The kloppy-shaped SkillCorner events reader, on a tiny synthetic match."""
import io
import json

import pandas as pd
import pytest

from buildup.io import load_events
from buildup.skillcorner_events import EventsDataset, SkillCornerEventsDeserializer, load

META = {"id": 7, "pitch_length": 105, "pitch_width": 68}
CSV = ("event_id,match_id,event_type,player_id,x_start,y_start\n"
       "1_1,7,player_possession,10,-20.0,3.0\n2_1,7,passing_option,11,-5.0,10.0\n3_1,7,off_ball_run,12,1.0,-4.0\n")


def test_load_from_buffers():
    ds = load(io.StringIO(json.dumps(META)), io.StringIO(CSV))
    assert isinstance(ds, EventsDataset) and ds.match_id == 7
    assert len(ds.events) == 3 and (ds.events["pitch_length"] == 105).all()
    assert list(ds.filter("off_ball_run")["player_id"]) == [12]


def test_event_type_filter_and_validation():
    ds = SkillCornerEventsDeserializer(["passing_option"]).deserialize(
        type("I", (), {"meta_data": io.StringIO(json.dumps(META)), "raw_data": io.StringIO(CSV)})())
    assert list(ds.events["event_type"]) == ["passing_option"]
    with pytest.raises(ValueError):
        SkillCornerEventsDeserializer(["goal"])


def test_io_load_events_uses_reader(tmp_path):
    d = tmp_path / "matches" / "7"
    d.mkdir(parents=True)
    (d / "7_match.json").write_text(json.dumps(META))
    (d / "7_dynamic_events.csv").write_text(CSV)
    ev = load_events(tmp_path, 7)
    pd.testing.assert_frame_equal(ev, load(d / "7_match.json", d / "7_dynamic_events.csv").events)
