"""SkillCorner dynamic events (Game Intelligence), shaped as the seed of a kloppy deserializer.

kloppy (PySport, BSD-3) reads SkillCorner *tracking* but has no reader for SkillCorner's dynamic
events, which hold the passing options, off-ball runs, on-ball engagements and phases this project
is built on. This module follows kloppy's deserializer layout so it can be ported upstream:

    kloppy                                           here
    ------------------------------------------------ -----------------------------------------------
    SkillCornerDynamicEventsInputs(meta_data, raw)   SkillCornerEventsInputs(meta_data, raw_data)
    SkillCornerDynamicEventsDeserializer             SkillCornerEventsDeserializer
      .deserialize(inputs) -> EventDataset             .deserialize(inputs) -> EventsDataset
    kloppy.skillcorner.load_dynamic_events(...)      load(meta_data, raw_data, event_types=None)

The dataset here is a light container (metadata dict + a pandas table) rather than kloppy's domain
objects, because three SkillCorner event types have no kloppy equivalent yet. The mapping below is
the proposal for that port:

    SkillCorner event_type   kloppy                                  notes
    ------------------------ --------------------------------------- ---------------------------------
    player_possession        PassEvent / CarryEvent / ShotEvent /    split on end_type; keeps
                             (loss -> BallOutEvent or next team)     start/end frames and pressure
    passing_option           (new) PassingOptionEvent                one per teammate available at a
                                                                     pass; xThreat, xPass, chosen flag
    off_ball_run             (new) OffBallRunEvent                   subtype: behind, coming_short...
    on_ball_engagement       PressureEvent (subtype: pressing,       pressing chains kept as
                             counter_press, recovery_press...)       qualifiers
    phases_of_play.csv       (new) phase annotations on the dataset  build_up, create, finish...

Conventions kept from the raw files (documented in io.py): metres, origin at the centre spot,
oriented so the event's own team attacks towards +x; event_id unique within a match only.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Iterable

import pandas as pd

EVENT_TYPES = ("player_possession", "passing_option", "off_ball_run", "on_ball_engagement")


@dataclass
class SkillCornerEventsInputs:
    meta_data: str | Path | IO   # {match_id}_match.json
    raw_data: str | Path | IO    # {match_id}_dynamic_events.csv


@dataclass
class EventsDataset:
    metadata: dict
    events: pd.DataFrame
    coordinate_system: str = "skillcorner: metres, origin centre spot, own team attacks +x"
    extra: dict = field(default_factory=dict)

    @property
    def match_id(self) -> int:
        return int(self.metadata["id"])

    def filter(self, event_type: str) -> pd.DataFrame:
        return self.events[self.events["event_type"] == event_type]

    def to_df(self) -> pd.DataFrame:
        return self.events


class SkillCornerEventsDeserializer:
    """Reads one match of SkillCorner dynamic events. Mirrors kloppy's EventDataDeserializer API."""

    provider = "skillcorner"

    def __init__(self, event_types: Iterable[str] | None = None):
        self.event_types = tuple(event_types) if event_types else None
        if self.event_types and not set(self.event_types) <= set(EVENT_TYPES):
            raise ValueError(f"unknown event types: {set(self.event_types) - set(EVENT_TYPES)}")

    @staticmethod
    def _read_json(src):
        if hasattr(src, "read"):
            return json.load(src)
        with open(src, encoding="utf-8") as f:
            return json.load(f)

    def deserialize(self, inputs: SkillCornerEventsInputs) -> EventsDataset:
        meta = self._read_json(inputs.meta_data)
        # read_csv on this ~300-column file returns a fragmented frame; copy() consolidates it.
        ev = pd.read_csv(inputs.raw_data, low_memory=False).copy()
        if self.event_types:
            ev = ev[ev["event_type"].isin(self.event_types)].reset_index(drop=True)
        ev = ev.assign(pitch_length=meta["pitch_length"], pitch_width=meta["pitch_width"])
        return EventsDataset(metadata=meta, events=ev)


def load(meta_data: str | Path | IO, raw_data: str | Path | IO, event_types: Iterable[str] | None = None) -> EventsDataset:
    """Load one match, like kloppy.skillcorner.load for tracking."""
    return SkillCornerEventsDeserializer(event_types).deserialize(SkillCornerEventsInputs(meta_data, raw_data))
