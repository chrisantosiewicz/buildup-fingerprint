# Should he have played the other pass? Valuing every passing option, and knowing what 20 matches can tell you

**Video (3 min):** https://www.youtube.com/watch?v=ciagQ0xSObU

## Introduction

The ball is at your feet in your own third, under a press. Who do you play it to? As a center back, and later as an analyst for Syracuse's women's team, I saw how much these decisions matter. Build-up losses happen close to your own goal, and here 15% of them became a dangerous counter (a box entry or shot within 10 s), against 2% in the final phase.

A coach judges each option on four things: will it arrive, what does it give us, what happens if it doesn't, and **what can the receiver do next?** A forward pass to a teammate surrounded by defenders isn't always better than switching the field.

This project prices all four, in goals, for every option SkillCorner logs. Then it asks a question most player ratings skip: **which numbers can actually separate players over 20 matches, and which only describe a position or a team?**

**Related work.** I build on Power et al. (2017), un-xPass (2023) and OBSO (2018), valuing every option and adding the receiver's next options and the cost of losing it ([docs/related_work.md](docs/related_work.md)).

## Quick start: two minutes, no data needed

```bash
git clone https://github.com/chrisantosiewicz/buildup-fingerprint && cd buildup-fingerprint
python -m venv .venv && source .venv/bin/activate      # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[app]"
buildup demo
```

Python 3.10-3.14; tested on Linux and Windows. The demo values one decision on invented data and opens the app.

## Methods

**Data.** SkillCorner events, passing options and broadcast tracking for 20 A-League matches, with 15,160 passing decisions, 2.4 options each. Every model is scored on matches it never saw.

**Option value.** For each option *o*:

> V(o) = c(o) · [ xThreat(o) + γ · P(o) ] − (1 − c(o)) · κ · C(o)

- **c, completion:** SkillCorner's xPass plus the space around each option from tracking, 0.3 s before the pass. Held-out AUC rises from 0.905 to 0.961.
- **P, progression:** the best option the receiver will have next (LightGBM): R² 0.51 vs 0.30 for xThreat alone. P learns only from passes that were played, but also scores the ones that weren't. Retraining it to weight passes players rarely pick barely changes the option rankings (rank correlation 0.998).
- **C, cost:** the chance that losing the ball there becomes a dangerous counter (2,752 turnovers, AUC 0.80), times goals per dangerous counter.
- **γ and κ** are coach dials ("how much the next pass counts", "how much we fear counters"), set to 1. Figure 2 shows other settings.

**From passes to players.** Each player gets three quality measures: decision quality (how close his choice was to the best option, counting big decisions more), provider (how much his pass sets up the receiver) and creator (possession value and forward options he adds on the ball). Plus eleven style measures, like long-pass share and back passes under pressure.

**Reliability before rankings.** Each player's estimate is pulled toward his position's average (empirical Bayes), more when he has few passes, and he only gets a tier when I'm 80% sure he's above or below average. It's packaged as `buildup.reliability` for any sport.

## Results

**Figure 1: One decision, every option priced.** Sydney FC, 63:10, under a high press. King's long ball (27% to arrive) was worth 15 mG less than the short pass to Kamijo, 1.5% of a goal on one pass.

![King's decision, every option priced](figures/hero_decision.png)

**Figure 2: Does picking the model's best option pay off?**

![Progress by option value, and the dial table](figures/fig2_does_it_work.png)

Across 12,086 decisions with two or more options, when a player picked the option V rates best, his team progressed (a higher third, the box or a shot within 10 s) 6.1 points more often, even when the pass landed in the same spot (95% CI 4.2-8.1). In the same kind of situation (phase, third, pressure, options, game state) the gain is +12.6 points, and the odds of conceding a dangerous counter fall by 48%. Every dial setting keeps both gains. Picking by progression alone more than doubles conceded danger, and only V improves both.

**Under a press, short and clean.** Pressed in their own third, forward passes of 15 m or less with no defender within 2 m of the lane arrived 92% of the time. Long, crowded ones were a coin flip (50%) and gave up 10 of 15 dangerous counters.

**What 20 matches can tell you.** For every measure I split each player's matches into odd and even and checked whether the two halves agree, within position (reliability: 0 is noise, 1 repeats perfectly).

- **Player styles** repeat from match to match, for example long-pass share (0.68), back passes under pressure (0.59), runs coming short (0.56).
- **Player quality** (provider 0.52, decision quality 0.47) is real but noisy. A typical player's provider estimate spans the 7th to 91st percentile of his position. So players get a tier only at 80% confidence. Creator is indicative only.
- **Teams are more reliable.** Directness and risk agree at r 0.74 and 0.71 between halves. Central Coast are the most direct; Melbourne City are patient and safe.

## Conclusion

**Practical use.** The Build-Up Explorer has three uses: **scouting** (player notes built only from supported measures, with clips), **opponent prep** (style, shape and where a team loses the ball) and **decision review** (replay any decision with every option priced, adjusting γ and κ).

**Limitations.**
- The typical player has about 3 games here. Every measure reaches reliability 0.8 at about 24, roughly one season.
- Options are those SkillCorner logs, so off-camera runners are missing.

**Next.** With a season of data, a club could search for a center back whose passing style fits their system, knowing which numbers to trust.

**Open source.** Tracking loads through **kloppy**'s SkillCorner deserializer, identical to my parser on all 20 matches (19.3 million player rows); **mplsoccer** draws the pitches. My events loader is shaped as a future kloppy contribution. Libraries and licenses: [docs/usage.md](docs/usage.md#libraries-and-licenses).

**Reproduce.** With SkillCorner's open data beside this repo (about 2 GB, git LFS):

```bash
git lfs install && git clone https://github.com/SkillCorner/opendata.git ../opendata
pip install -e ".[dev,app]" && pytest
python scripts/option_value.py --data ../opendata/data --out outputs    # then the steps in docs/usage.md#pipeline
buildup app --results outputs
```

Every number above traces to `outputs/` ([where each comes from](docs/usage.md#pipeline)). MIT license; no data committed.
