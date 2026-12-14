# Progression model (P): target and checks

P is the best option the receiver will have next: max(xPass × xThreat) over his options at the start of his possession. If no option is flagged at the start, it uses the best option logged later in the same possession, and 0 if there is none at all (a dead end).

- **Training rows:** chosen, completed passes whose receiver's next possession is found (11,886 rows).
- **Shot receptions are left out** (323 rows, 2.6%). When the receiver shoots there is no next pass to value, and SkillCorner logs no options for half of these, which makes their target a false 0. A pass into a shooting position is credited through the reward term (xThreat). We tested labelling these rows positively, using max(best next pass, xThreat at reception), and rejected it: R² rises to 0.61, but xThreat alone reaches 0.54, because the label is partly an input, and V would then count the shot twice.
- **Model:** LightGBM with a Tweedie loss, since the target is a spike near 0 plus a long tail. Features are measured at the pass moment and exist for every option, chosen or not.
- **Score:** nested CV grouped by match gives R² 0.51 (per fold 0.45 to 0.54), against 0.30 for xThreat alone and 0.42 for Ridge. Default and tuned settings score the same.
- **Downstream:** compared with the earlier target (R² 0.42), V's outcome AUCs are unchanged (progress within 10 s 0.621 vs 0.619) and rankings barely move (Spearman: option V 0.99, provider 0.995, decision-maker 0.93; events-only runs).
