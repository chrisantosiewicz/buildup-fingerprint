"""Tables for the Team styles pitch map and scouting card.

Usage:
    python scripts/team_maps.py --data path/to/opendata/data --results outputs

Reads the raw tracking and phases of play (for the average shape), plus turnovers.parquet,
option_values.csv, team_style.csv and situations.json from --results. Writes:

  team_shape.csv   average position of each player, per team and state ("in possession" = the team's own
                   build-up and create phases, "out of possession" = the opponent's build-up and create phases),
                   attacking left to right. Sampled twice a second; extrapolated positions included.
  team_zones.csv   per team and pitch zone (6 x 4 grid), per match with the league average per team-match:
                   in possession, losses, losses that became a chance, value of passes played from the zone and
                   passes under a high press; out of possession, the opponent's passes and how many of them this
                   team pressed hard (zone in this team's frame), and this team's regains and the chances they led to.
  team_losses.csv  every open-play loss with where it was lost and won back, how, and whether it became a chance.
  matches.csv      one row per match with a readable label (home, score, away, date).
  team_card.json   the "how to press them" numbers per team, with league ranks, and who loses it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from buildup.io import list_match_ids, load_match_meta
from buildup.tracking import attack_sign, player_table, tracking_path

BUILDUP = ("build_up", "create")
X_EDGES = np.linspace(-52.5, 52.5, 7)       # six bands of 17.5 m: own third = first two
Y_EDGES = np.linspace(-34, 34, 5)           # four lanes of 17 m
STEP = 5                                    # every 5th frame = 2 per second


def _zone(x: pd.Series, y: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    zx = np.clip(np.digitize(x, X_EDGES) - 1, 0, 5)
    zy = np.clip(np.digitize(y, Y_EDGES) - 1, 0, 3)
    return zx, zy


def match_shape(data: Path, match_id: int) -> pd.DataFrame:
    """Per player and state, summed x / y / frame counts for one match (team-relative, attacking +x)."""
    meta = load_match_meta(data, match_id)
    ph = pd.read_csv(data / "matches" / str(match_id) / f"{match_id}_phases_of_play.csv",
                     usecols=["frame_start", "frame_end", "team_in_possession_id", "team_in_possession_phase_type"])
    ph = ph[ph["team_in_possession_phase_type"].isin(BUILDUP)]
    # frame -> team in possession during a build-up / create phase
    owner = {}
    for fs, fe, t in zip(ph["frame_start"], ph["frame_end"], ph["team_in_possession_id"]):
        for f in range(int(fs) - int(fs) % STEP + STEP, int(fe) + 1, STEP):
            owner[f] = t
    rows = []
    with open(tracking_path(data, match_id), encoding="utf-8") as fh:
        for line in fh:
            # cheap pre-filter on the frame number before parsing the JSON
            fr = int(line[10:line.index(",")])
            if fr % STEP or fr not in owner:
                continue
            d = json.loads(line)
            if d["period"] is None:
                continue
            for p in d["player_data"]:
                rows.append((fr, d["period"], owner[fr], p["player_id"], p["x"], p["y"]))
    if not rows:
        return pd.DataFrame()
    tr = pd.DataFrame(rows, columns=["frame", "period", "owner", "player_id", "x", "y"])
    pl = player_table(meta).set_index("player_id")
    tr = tr.join(pl[["team_id", "short_name", "number", "role"]], on="player_id").dropna(subset=["team_id"])
    sign = {(t, p): attack_sign(meta, int(t), int(p)) for t in tr["team_id"].unique() for p in tr["period"].unique()}
    s = np.array([sign[(t, p)] for t, p in zip(tr["team_id"], tr["period"])])
    tr["x"], tr["y"] = tr["x"] * s, tr["y"] * s
    tr["state"] = np.where(tr["owner"] == tr["team_id"], "in possession", "out of possession")
    g = tr.groupby(["team_id", "state", "player_id", "short_name", "number", "role"]).agg(
        sx=("x", "sum"), sy=("y", "sum"), frames=("x", "size")).reset_index()
    g["match_id"] = match_id
    return g


def team_names(data: Path, ids: list[int]) -> dict:
    out = {}
    for m in ids:
        meta = load_match_meta(data, m)
        for side in ("home_team", "away_team"):
            out[meta[side]["id"]] = meta[side]["short_name"]
    return out


def shapes(data: Path) -> pd.DataFrame:
    ids = list_match_ids(data)
    parts = [match_shape(data, m) for m in ids]
    g = pd.concat([p for p in parts if len(p)], ignore_index=True)
    names = team_names(data, ids)
    out = g.groupby(["team_id", "state", "player_id", "short_name", "number", "role"]).agg(
        sx=("sx", "sum"), sy=("sy", "sum"), frames=("frames", "sum"), matches=("match_id", "nunique")).reset_index()
    out["x"], out["y"] = out["sx"] / out["frames"], out["sy"] / out["frames"]
    out["team"] = out["team_id"].map(names)
    tot = out.groupby(["team_id", "state"])["frames"].transform("sum")
    out["share"] = out["frames"] / tot * 11          # 1.0 = on the pitch for all of the team's sampled frames
    return out.drop(columns=["sx", "sy"]).sort_values(["team", "state", "frames"], ascending=[True, True, False])


def matches(data: Path) -> pd.DataFrame:
    """One row per match with a readable label: "Brisbane FC 2-3 Adelaide United, 23 Nov"."""
    rows = []
    for m in list_match_ids(data):
        j = load_match_meta(data, m)
        date = pd.Timestamp(j["date_time"])
        home, away = j["home_team"]["short_name"], j["away_team"]["short_name"]
        hs, as_ = j.get("home_team_score"), j.get("away_team_score")
        rows.append({"match_id": m, "date": date.date().isoformat(), "home": home, "away": away,
                     "home_score": hs, "away_score": as_,
                     "label": f"{home} {hs}-{as_} {away}, {date.day} {date.strftime('%b')}"})
    return pd.DataFrame(rows).sort_values("date")


def zones(turnovers: pd.DataFrame, opts: pd.DataFrame, team_matches: pd.Series) -> pd.DataFrame:
    """Per team and zone, per match; plus the league average per team-match."""
    t = turnovers.copy()
    t["zx"], t["zy"] = _zone(t["loss_x"], t["loss_y"])
    t["team"] = t["losing_team"]
    lz = t.groupby(["team", "zx", "zy"]).agg(losses=("turnover_id", "size"), chance_losses=("dangerous_10s", "sum"))
    c = opts[opts["chosen"]].copy()
    c["zx"], c["zy"] = _zone(c["passer_x"], c["passer_y"])
    c["team"] = c["team_shortname"]
    c["high_press"] = c["passer_pressure_id"] >= 4
    vz = c.groupby(["team", "zx", "zy"]).agg(passes=("V", "size"), value_mG=("V", lambda v: v.sum() * 1000),
                                             pressed=("high_press", "sum"))
    # out of possession: the opponent's passes, flipped into this team's frame, and this team's regains
    teams_in = c.groupby("match_id")["team"].unique()
    other = {(m, t): next((u for u in ts if u != t), None) for m, ts in teams_in.items() for t in ts}
    c["defender"] = [other.get((m, t)) for m, t in zip(c["match_id"], c["team"])]
    c["dzx"], c["dzy"] = _zone(-c["passer_x"], -c["passer_y"])
    pz = c.groupby(["defender", "dzx", "dzy"]).agg(opp_passes=("V", "size"), opp_pressed=("high_press", "sum"))
    pz.index.names = ["team", "zx", "zy"]
    t["rzx"], t["rzy"] = _zone(t["regain_x"], t["regain_y"])
    rz = t.groupby(["regaining_team", "rzx", "rzy"]).agg(regains=("turnover_id", "size"),
                                                         regain_chances=("dangerous_10s", "sum"))
    rz.index.names = ["team", "zx", "zy"]
    full = pd.MultiIndex.from_product([sorted(team_matches.index), range(6), range(4)], names=["team", "zx", "zy"])
    z = lz.join(vz, how="outer").join(pz, how="outer").join(rz, how="outer").reindex(full).fillna(0).reset_index()
    z["matches"] = z["team"].map(team_matches)
    for col in ["losses", "chance_losses", "passes", "value_mG", "pressed", "opp_passes", "opp_pressed", "regains",
                "regain_chances"]:
        z[f"{col}_pm"] = z[col] / z["matches"]
        league = z.groupby(["zx", "zy"])[col].sum() / team_matches.sum()
        z[f"{col}_league"] = [league[(a, b)] for a, b in zip(z["zx"], z["zy"])]
    z["x0"], z["x1"] = X_EDGES[z["zx"]], X_EDGES[z["zx"] + 1]
    z["y0"], z["y1"] = Y_EDGES[z["zy"]], Y_EDGES[z["zy"] + 1]
    return z


def _rank(s: pd.Series, team: str, high_is: str) -> dict:
    """Value, league rank (1 = most), league median, and a short read."""
    v = float(s[team])
    rank = int(s.rank(ascending=False, method="min")[team])
    return {"value": round(v, 4), "rank": rank, "of": int(s.notna().sum()), "league": round(float(s.median()), 4),
            "high_is": high_is}


def card(turnovers: pd.DataFrame, team_style: pd.DataFrame, sit: dict | None, team_matches: pd.Series) -> dict:
    t = turnovers[turnovers["loss_phase_type"].isin(BUILDUP)].copy()
    t["own_third"] = t["loss_x"] < -17.5
    t["pressed"] = t["loss_pressure_id"] >= 4
    per = t.groupby("losing_team").agg(losses=("turnover_id", "size"), own=("own_third", "sum"),
                                       chances=("dangerous_10s", "sum"))
    per = per.reindex(team_matches.index).fillna(0)
    m = team_matches
    metrics = {
        "buildup_losses_pm": per["losses"] / m,
        "own_third_losses_pm": per["own"] / m,
        "chances_after_buildup_loss_pm": per["chances"] / m,
    }
    for col in ["back_under_pressure", "long_share", "directness"]:
        if col in team_style:
            metrics[col] = team_style[col].reindex(m.index)
    if sit:
        kt = pd.DataFrame(sit["keeper"]["teams"]).set_index("team_shortname")
        metrics["keeper_short"] = kt["short_share"].reindex(m.index)
        metrics["keeper_lost10"] = kt["lost10"].reindex(m.index)
    high_is = {"buildup_losses_pm": "bad", "own_third_losses_pm": "bad", "chances_after_buildup_loss_pm": "bad",
               "back_under_pressure": "neutral", "long_share": "neutral", "directness": "neutral",
               "keeper_short": "neutral", "keeper_lost10": "bad"}
    out = {}
    for team in m.index:
        tt = t[t["losing_team"] == team]
        who = (tt.groupby(["loss_player_name", "loss_player_position"])
               .agg(losses=("turnover_id", "size"), pressed=("pressed", "sum"), chances=("dangerous_10s", "sum"),
                    dispossessed=("lost_by", lambda s: (s == "dispossessed").sum()))
               .sort_values(["losses", "chances"], ascending=False).head(5).reset_index())
        how = tt.groupby("lost_by").agg(n=("turnover_id", "size"), chances=("dangerous_10s", "sum")).reset_index()
        out[team] = {"matches": int(m[team]),
                     "metrics": {k: _rank(v, team, high_is[k]) for k, v in metrics.items() if pd.notna(v.get(team))},
                     "who": who.to_dict(orient="records"),
                     "how": how.to_dict(orient="records"),
                     "buildup_losses": int(len(tt))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--results", default="outputs")
    ap.add_argument("--skip-shape", action="store_true", help="reuse an existing team_shape.csv")
    args = ap.parse_args()
    data, R = Path(args.data), Path(args.results)

    turnovers = pd.read_parquet(R / "turnovers.parquet")
    opts = pd.read_csv(R / "option_values.csv", low_memory=False,
                       usecols=["decision_id", "match_id", "team_shortname", "passer_x", "passer_y", "V", "chosen",
                                "passer_pressure_id"])
    team_style = pd.read_csv(R / "team_style.csv", index_col=0)
    sit_path = R / "situations.json"
    sit = json.loads(sit_path.read_text()) if sit_path.exists() else None
    team_matches = opts.groupby("team_shortname")["match_id"].nunique()

    matches(data).to_csv(R / "matches.csv", index=False)
    if not args.skip_shape:
        shapes(data).to_csv(R / "team_shape.csv", index=False)
    zones(turnovers, opts, team_matches).to_csv(R / "team_zones.csv", index=False)
    turnovers[["match_id", "losing_team", "loss_x", "loss_y", "lost_by", "loss_phase_type", "loss_player_name",
               "loss_pressure_id", "dangerous_10s", "regaining_team", "regain_x", "regain_y", "regain_type",
               "regain_player_name"]].to_csv(R / "team_losses.csv", index=False)
    (R / "team_card.json").write_text(json.dumps(card(turnovers, team_style, sit, team_matches), indent=1,
                                                 default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print("wrote team_shape.csv, team_zones.csv, team_losses.csv, team_card.json to", R)


if __name__ == "__main__":
    main()
