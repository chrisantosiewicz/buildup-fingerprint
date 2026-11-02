# Rest defense: what we tested, what we found, what it's still worth

Summary of the rest-defense study that started this project. Numbers come from `scripts/turnover_danger.py` and `scripts/rest_defense.py`.

## The question
When a team loses the ball in open play, does its rest defense (how many players are behind the ball, in what shape, and how fast they recover) change how dangerous the opponent's counter-attack is, beyond where the ball was lost and won?

## What we did
- 2,752 open-play turnovers from 20 A-League 2024/25 matches (2,701 with usable tracking).
- Danger = box entry or shot within 10 s of the regain (7.3%). Checked against SkillCorner's possession value: it separates shots from non-shots with AUC 0.89.
- Rest defense measured from tracking at three moments: **setup** (2 s before the loss), **at the loss**, and **reaction** (recovery runs and pressure from the loss to the regain). All anchored to the spot of the loss.
- Models tested with whole matches held out (5-fold, grouped by match), match-level bootstrap for intervals.

## What we found
| Model | AUC |
|---|---|
| Where the ball was lost | 0.74 |
| + where it was won | **0.80** |
| + where it was won + rest-defense setup 2 s before | 0.80 |

Added to where the ball was lost alone, each rest-defense block also adds nothing (95% intervals of the AUC gain, match bootstrap):

| Added | AUC | Gain |
|---|---|---|
| + rest-defense setup 2 s before | 0.74 | −0.015 to +0.006 |
| + shape at the loss | 0.74 | −0.009 to +0.012 |
| + reaction up to the regain | 0.75 | −0.003 to +0.017 |

`scripts/rest_defense.py` reports both versions: `models` (loss location as the baseline) and `models_with_regain_location` (loss and regain location, with the same intervals).

**Headline:** once you know where the ball was lost and where it was won, rest-defense numbers add nothing measurable to how dangerous the counter becomes. Same for metres gained and for midfield turnovers on their own.
The only visible pattern is descriptive: in midfield, losing it while outnumbered behind the ball led to danger 10.4% of the time (n = 67), against 3.5% with four or more spare players (n = 86).

## Two mistakes we caught (worth showing: they make the method credible)
1. **The regain-location trap.** An early version said shape lifted the model from 0.73 to 0.82. That was the count of players behind the ball standing in for *how deep the ball was won*. Adding the regain spot to the baseline removed the effect.
2. **The moving-ball leak.** Counting "players behind the ball" relative to the moving ball after the loss partly measures the counter-attack itself (the attack carries the ball past defenders). Anchoring to the loss spot, and ending reaction at the regain, removed it.

## Limitations (for the presentation)
- **No measurable effect is not zero effect.** The intervals rule out large effects (above roughly +0.015 AUC), not small ones. About 200 dangerous outcomes is little statistical power.
- **Broadcast camera.** When the ball is lost in the attacking third, the full back four is on camera only 6% of the time (81% in the own third). Counts there rely on SkillCorner's estimated positions.
- **Observational data.** Teams choose their rest defense; strong teams may keep fewer back *because* they dominate. We compare like with like on location, but this isn't causal.
- **Coarse features.** Counts, lines and balance, not individual matchups (an isolated centre-back 1v1, a free runner in behind).
- **One league, 20 matches, 13 teams**, 10 s horizon, and SkillCorner's own possession-value and xThreat models as inputs.

## What rest defense is still worth to this project
1. **It reframes risk.** If extra bodies behind the ball don't measurably reduce danger, then the cost of losing the ball is set mainly by *where* you can lose it. That is exactly the turnover-cost term in the build-up model: a pass's risk is about where it can be intercepted.
2. **It may cost you on the ball.** Players kept back are players who aren't passing options. The build-up model can test this directly: do teams with more players behind the ball have fewer, or less valuable, options ahead? If so, the message to coaches is sharper: rest defense costs build-up options and buys no measurable safety.
3. **A coaching vocabulary and viewer.** The 2+1 / 3+2 shape labels and the setup vs reaction split are reusable tools in the package, even with no measurable effect.
4. **A test that can be repeated.** Finalists may get more A-League data (from 8 Jan). The pipeline reruns as is, with more power.
