# AI Sous Chef: Task Prioritization in a PlateUp!-Style Kitchen

**CS 4100: Artificial Intelligence (Fall 2026) · Draft Project Report · December 11, 2026**

**Author:** Ava Czarnecki (individual project)

> **Draft status.** Sections 1 to 8 are written from the experiments completed so far. Items marked **TODO** are the remaining work for the final report (Section 10).

## Abstract

PlateUp! players constantly decide which kitchen task to do next (prep, cook, serve, wash) while customers' patience runs down. This project asks whether a *learned* policy can prioritize these tasks better than hand-written priority rules. I formulate a simplified kitchen as a fully observable semi-Markov decision process (SMDP), build a stochastic simulator with four difficulty levels, and compare random, fixed-priority, greedy (hand-set and tuned) and tabular Q-learning policies on identical held-out episodes. **The main result is negative.** A greedy urgency-scored rule whose six weights are tuned by random search is the strongest policy at every level, and it is much stronger than the hand-set version under load (rush: 322.7 vs 306.3 reward). Tabular Q-learning (5 independent training runs per setting) beats the plain fixed-priority rule on the easy and medium levels but never beats tuned greedy, and it is clearly worse on the resource-constrained `hard` level. The analysis explains which design choices mattered for Q-learning (learning-rate schedule, state features, discount factor) and which of my own hypotheses were wrong.

## 1. Problem and motivation

In PlateUp!, a restaurant-management game, the player repeatedly chooses among competing tasks: preparing food, loading an oven, serving a finished dish and washing plates. Meanwhile customers' patience decreases, so delaying the wrong task makes an order get abandoned. A good *recommender* would tell the player what to do next; this project studies the decision problem behind it. The system is advisory only and never controls the player's character.

The research question, from the proposal, is: **can an AI-based decision-making method prioritize kitchen tasks more effectively than a basic priority system?** This is a sequential decision problem under uncertainty (random customer arrivals and patience), which connects directly to the course's MDP and reinforcement-learning module.

## 2. Technical problem statement

I model the kitchen as a fully observable **semi-Markov decision process**: decisions happen at task boundaries, but tasks take different amounts of time and the world keeps evolving while a task runs.

* **Input (state).** For every customer: the stage of its order (RAW, PREPPED, COOKING, READY) and its remaining patience; plus the number of clean plates, dirty plates and free ovens.
* **Output (action).** One task type from {PREP, COOK, SERVE, WASH, WAIT}. Each task acts on the most urgent eligible order (least remaining patience). Invalid actions are masked: SERVE needs a ready dish and a clean plate; COOK needs a prepped dish and a free oven.
* **Dynamics.** Discrete ticks. PREP takes 3 ticks, loading an oven 1, unattended cooking 8, SERVE 2, WASH 3. A dish occupies an oven from COOK until SERVE; serving uses a clean plate and creates a dirty one. Customers arrive with probability *p* per tick (at most 4 present), have patience drawn from U(30, 50) ticks and leave when it reaches 0. Episodes last 300 ticks. Because actions last several ticks, the learning update discounts by γ raised to the action's duration.
* **Reward.** +10 for serving plus up to +5 scaled by remaining patience; −10 per abandoned customer; +0.5 shaping for a useful PREP, COOK or WASH; −0.01 per tick.
* **Metrics** (from the proposal): total reward (primary), orders served, orders abandoned, average completion time and patience remaining at service.

**Worked example.** One READY order with 3 of 40 patience left, one RAW order with 40 of 40, two clean plates. The greedy rule scores SERVE at about 3 + 4 × 0.93 = 6.7 and PREP at 1 + 4 × 0 = 1.0, so it recommends SERVE: the customer closest to leaving gets served first. This case is a unit test.

## 3. Environment and evaluation protocol

No external dataset is used; I wrote a stochastic simulator in pure Python (`sous_chef/env.py`). Four settings vary the difficulty:

| level | arrival probability *p* | patience (ticks) | ovens | starting clean plates | cook / wash ticks |
|---|---|---|---|---|---|
| easy | 0.08 | 30–50 | 2 | 2 | 8 / 3 |
| medium | 0.14 | 30–50 | 2 | 2 | 8 / 3 |
| rush | 0.22 | 25–40 | 2 | 2 | 8 / 3 |
| hard | 0.18 | 25–40 | 1 | 1 | 10 / 4 |

**Protocol.** Every policy is evaluated on the **same 300 held-out episodes** (seeds 0–299), so differences can be analysed in a paired way. Training seeds (10,000 and above) and greedy-tuning seeds (9,000,000 and above) never overlap the test seeds. Q-learning results use **5 independent training runs** per setting; each is evaluated on the same 300 test episodes. An episode takes milliseconds, so every experiment finishes in minutes. Thirteen unit tests cover scenarios with obvious correct answers and the state features.

## 4. Methods

### 4.1 Non-learning policies
1. **Random:** a uniformly random valid non-WAIT action (sanity floor).
2. **Fixed priority:** always SERVE > COOK > PREP > WASH, ignoring urgency. This is the "basic priority system" the AI must beat.
3. **Greedy urgency-scored (the proposal's baseline).** For each valid task, `score = stage weight + w_urgency × urgency`, where urgency = 1 − patience / initial patience of the target order. WASH gets an extra bonus when a dish is waiting but no clean plate exists. The policy takes the highest score. It has six weights (`w_serve, w_cook, w_prep, w_wash, w_urgency, w_wash_blocked`).
   * **Hand-set weights** (3, 2, 1, 0.5, 4, 3) were my initial guess.
   * **Tuned weights.** A baseline with guessed weights could be a straw man, so I tuned them per level by **random search**: 200 candidates (the hand-set weights plus 199 random ones) scored on 60 tuning episodes, the best 8 (and the hand-set weights) re-scored on 300 different tuning episodes, and the winner kept. Tuning seeds are disjoint from the test seeds.

### 4.2 Tabular SMDP Q-learning
Q-learning, adapted to tasks of different durations, learns action values from experience:

```
for each training episode:  s <- reset(new seed)
  while not done:
    a  <- epsilon-greedy over VALID actions using Q[s]
    s', r, done, d <- step(a)                 # d = ticks the action took
    target <- r + (0 if done else gamma^d * max_{a' valid in s'} Q[s'][a'])
    Q[s][a] += alpha(s,a) * (target - Q[s][a])
```

Settings: 30,000 training episodes; ε decays linearly from 1.0 to 0.05 over the first 80% of training (so it reaches its floor at episode 24,000); per-(state, action) learning rate α = max(0.01, 1 / n^0.7), where *n* is the number of updates of that pair; γ ∈ {0.97, 0.995}.

### 4.3 State designs, and keeping the state space manageable
Tabular Q-learning becomes impractical when the state space is large, so I deliberately kept the state and action spaces small:

* **Few actions.** The agent chooses only a *task type* (5 actions), not a specific order; the target is always the most urgent eligible one. The action count does not grow with the number of customers.
* **Aggregated, capped features.** Patience is reduced to 3 buckets (critical, medium, comfortable) plus "no order"; stage counts, plates and ovens are capped at 2 or 3.
* **Three state designs** (compared in the experiments):

| design | features | visited states (mean) |
|---|---|---|
| `coarse` | count of orders per stage, the *minimum* patience bucket over all customers, clean plates, dirty plates, free ovens | 450–465 (easy–rush); about 200 (hard) |
| `rich` | patience bucket of the order each task type would act on (RAW, PREPPED, READY), number of cooking and raw orders, clean plates, dirty plates, free ovens | 440–565; about 220 (hard) |
| `rich_counts` | `rich` plus the number of prepped and ready dishes (each capped at 2) | 600–755; about 320 (hard) |

* **Size.** The naive product of feature ranges is large (up to about 140,000 for `rich_counts`), but most combinations are impossible with at most 4 customers: the agent visited only **200 to 755 distinct states**, so each Q-table is tiny and training takes under a minute per run.

### 4.4 What is mine and what is existing
Q-learning and SMDP discounting are standard (course material; references to be added). The simulator, the PlateUp!-specific formulation, the state designs, the tuning procedure and all experiments are original to this project. No external RL libraries are used. See Section 9 for how AI tools were used.

## 5. Experiments and results

**Hypotheses (stated before the final runs).**
* **H1.** Urgency-aware greedy beats the fixed-priority rule, and tuning its weights strengthens it.
* **H2.** Q-learning with a suitable state matches or exceeds greedy.
* **H3.** Learning helps most when resources are tight (`hard`), where fixed weights may not capture the trade-offs.

### 5.1 Main comparison

Mean total reward per episode on the 300 test episodes (baselines: ± 95% CI over episodes). Q-learning shows the mean over 5 training runs, with the min–max over runs; the design was selected per level using **training** reward only (last 5,000 training episodes), never test results.

| level | random | fixed-priority | greedy (hand-set) | greedy (tuned) | Q-learning (selected design) |
|---|---|---|---|---|---|
| easy | 291.3 ± 4.9 | 309.8 ± 5.4 | 311.7 ± 5.5 | **312.7 ± 5.6** | 311.1 (310.0–311.8), rich_counts, γ=0.97 |
| medium | 354.5 ± 3.4 | 397.4 ± 3.0 | 403.8 ± 2.9 | **406.6 ± 2.7** | 402.7 (399.9–403.9), rich_counts, γ=0.97 |
| rush | 241.6 ± 4.4 | 302.5 ± 3.4 | 306.3 ± 3.3 | **322.7 ± 3.4** | 297.4 (275.7–307.3), coarse, γ=0.97 |
| hard | −45.1 ± 5.0 | 5.4 ± 5.6 | 6.3 ± 5.5 | 6.2 ± 5.5 | −11.2 (−34.9 to 2.6), coarse, γ=0.97 |

![Held-out comparison](results/final/fig_final_policies.png)

Orders abandoned per episode on `rush`: random 8.6, fixed-priority 6.5, greedy hand-set 6.4, **greedy tuned 4.7**, Q-learning 6.7. On `hard` all non-random policies abandon about 17 orders per episode.

### 5.2 Paired differences

Differences are computed on identical test episodes. The Q-learning columns give the mean over the 5 training runs and each run's value.

| level | tuned − hand-set greedy | tuned greedy − fixed-priority | Q-learning − tuned greedy | runs with Q > tuned greedy | Q-learning − fixed-priority | runs with Q > fixed-priority |
|---|---|---|---|---|---|---|
| easy | +0.94 ± 0.44 | +2.89 ± 0.81 | −1.62 (−2.7, −0.8, −2.1, −1.5, −1.0) | 0/5 | +1.27 (+0.2 to +2.1) | 5/5 |
| medium | +2.79 ± 1.14 | +9.21 ± 1.71 | −3.94 (−3.1, −6.7, −2.7, −4.2, −2.9) | 0/5 | +5.27 (+2.5 to +6.5) | 5/5 |
| rush | +16.41 ± 2.70 | +20.26 ± 2.64 | −25.30 (−15.7, −15.5, −29.7, −47.1, −18.6) | 0/5 | −5.04 (−26.8 to +4.8) | 3/5 |
| hard | −0.11 ± 0.16 | +0.81 ± 1.44 | −17.38 (−9.2, −3.5, −29.4, −41.1, −3.7) | 0/5 | −16.57 (−40.3 to −2.7) | 0/5 |

### 5.3 Learning curves and design comparison

![Q-learning training curves](results/final/fig_final_curves.png)

Mean reward over the 5 training runs for every Q-learning design (full table in Appendix A), on the test episodes:

| design | easy | medium | rush | hard |
|---|---|---|---|---|
| coarse, γ=0.97 | 310.2 | 402.8 | 297.4 | **−11.2** |
| coarse, γ=0.995 | 297.7 | 389.8 | 280.9 | −20.2 |
| rich, γ=0.97 | 310.3 | **404.0** | **305.0** | −242.7 |
| rich, γ=0.995 | 297.4 | 382.6 | 253.7 | −108.4 |
| rich_counts, γ=0.97 | **311.1** | 402.7 | 296.2 | −62.4 |
| rich_counts, γ=0.995 | 306.6 | 390.7 | 274.5 | −75.5 |
| *tuned greedy* | *312.7* | *406.6* | *322.7* | *6.2* |

**Earlier ablation on learning rate** (milestone, 3 training runs, `coarse` state, medium / rush): a constant α = 0.1 gave 342.7 / 257.8, while the decaying α gave 402.4 / 302.5. All results above use the decaying α.

**Tuned greedy weights** (Appendix B) differ by level: on `rush` the search raised `w_urgency` from 4 to 7.2, raised `w_cook` and `w_prep` from 2 and 1 to 5.8 and 5.6, and lowered `w_serve` from 3 to 2.0: under load it pays to keep the pipeline full and let urgency, not the stage, decide what to do.

## 6. Analysis

* **H1 is supported.** Tuned greedy beats fixed-priority on easy, medium and rush (+2.9, +9.2, +20.3, all well outside the confidence intervals). Tuning mattered most under load: on `rush` it adds +16.4 reward and cuts abandoned orders from 6.4 to 4.7. With the milestone's hand-set weights greedy was only about 0.6–1.6% better than fixed-priority, which suggested the simulator could not separate smart from naive policies; **that conclusion was wrong, because the baseline was under-tuned.** On `hard`, tuning changes nothing (6.2 vs 6.3): the oven and plate bottleneck dominates, and no weight setting does better.
* **H2 is not supported.** Q-learning beats the plain fixed-priority rule on easy and medium (5 of 5 runs each, +1.3 and +5.3) but is below tuned greedy in **0 of 5 runs at every level**. On easy and medium the gap is small (−1.6, −3.9, about 0.5–1%); on `rush` it is large (−25.3) and the runs vary a lot (−15.5 to −47.1).
* **H3 is not supported.** On `hard` Q-learning (−11.2) is better than random (−45.1) but worse than fixed-priority (+5.4) and both greedy versions (+6.3 and +6.2), and even its best run only reaches +2.6.
* **Training length is not the explanation.** The learning curves rise while ε is decaying and are **flat from about episode 24,000 on easy, medium and rush** (for example medium, `coarse`: 398.1 at episode 24,500, 396.9 at 30,000), exactly when ε reaches its 5% floor. This contradicts my milestone statement that the curves were "still rising". Only `coarse` on `hard` is still improving slowly (−17 to −8).
* **Learning-rate schedule mattered more than state features on the easier levels.** Switching from a constant to a decaying α lifted `coarse` from 343 to 402 (medium) and 258 to 303 (rush). My initial diagnosis, state aliasing, was wrong. My explanation (a hypothesis I have not tested directly) is that returns are noisy because arrivals and patience are random, so a constant α keeps shifting Q-values and the greedy-in-Q policy flips between near-ties.
* **γ = 0.995 is worse on easy, medium and rush for every state design** (e.g. easy: 297 vs 310 for `coarse`; rush `rich`: 254 vs 305), with much larger spread between runs. A longer horizon makes the noisy returns matter more. It helped only the `rich` state on `hard` (−243 to −108).
* **The `hard` collapse, revisited.** With the `rich` state and γ=0.97, the agent learned to almost never serve (0.5 orders served per episode on average; reward −243). My milestone hypothesis was that `rich` loses the number of dishes occupying ovens. A unit test showed this was **only partly right**: a ready dish already occupies an oven, so the free-oven count in `rich` already reveals a blocked oven. The feature that `rich_counts` actually adds is the number of *prepped* and *ready* dishes, and it removes the collapse (9.4 orders served, reward −62), so those counts do help. But the **simpler `coarse` state works best** on `hard` (−11), with fewer visited states (about 200 vs 315). A plausible but untested reason is that fewer states means each value is updated more often, so credit for the long prep → cook → serve chain propagates back faster.
* **Why Q-learning loses to tuned greedy under load (hypothesis).** Greedy uses the continuous urgency of the target order; the Q-learning state keeps only 3 patience buckets, so it cannot express fine urgency trade-offs, and its returns are noisy. I have not tested this (for example by adding a finer patience bucket).
* **Caveats.** The five training runs per setting are few, and the per-level selection of the design uses a noisy training signal (for example on `rush` the selected `coarse` design scores 297.4 on the test episodes, but `rich` γ=0.97 scores 305.0). Greedy is tuned per level while Q-learning is also trained per level, which is a fair parallel, but neither was tuned beyond the small searches described.

## 7. Live-game integration (PlateUp!)

The proposal's stretch goal is a recommender that reads live game state. Progress and status:

* **Documentation studied.** The official modding documentation says mods are plain .NET DLLs placed in a named folder inside a `Mods` folder next to the game executable; the game automatically loads any class implementing `IModSystem`; mods must use manual entity queries; and the documentation's own example is a plain DLL with no helper library (KitchenLib is optional). The game's own log on this machine confirms the search path (`...\PlateUp\PlateUp\Mods`).
* **Verified from the game's assemblies.** Components for everything the project needs exist (`CPatience` with `StartTime` and `RemainingTime`, customer-group phase markers such as `CGroupAwaitingOrder` and `CGroupPhaseFood`, `CItem`, `CItemUndergoingProcess`, `CAppliance`, `CPlayer`).
* **Built.** A read-only mod (`integration/mod/StateDump.cs`) writes a JSON snapshot of customer patience and phase, plus item-ID and appliance-ID counts, twice per second. It compiles against the installed game assemblies (re-checked on December 11). A Python recommender (`integration/live_recommender.py`) reads the snapshot and prints a recommendation with the same policy code as the simulator; it was tested on a hand-made sample snapshot only.
* **Not yet done (TODO).** The mod has **not been loaded in the game**, so it is unverified that it loads, what units `CPatience` uses, and which item IDs are plates and dishes.
* **The simulator-to-game gap.** The simulator knows each dish's stage and owner. The game does not expose "which dish belongs to which customer and how far along it is" through one component, so the live recommender can only *approximate* order stages from item-ID counts; a faithful mapping would need to follow the `COrderAcceptance`, `CBelongsToGroup` and `CItemUndergoingProcess` links. This is a limitation of the current design, not something I have solved.

## 8. Discussion

**Surprises and challenges.** (1) The strongest policy is a six-weight rule, not a learned one; the lesson is that the baseline must be tuned as seriously as the learner. (2) Two of my diagnoses were wrong (state aliasing; "still rising" curves), and one was only partly right (the `hard` collapse); testing each with an ablation or a unit test is what exposed them. (3) Reward-shaping and discounting interact: the 10-tick cook plus abandonment penalties make long-horizon credit assignment hard for tabular methods. (4) The modding documentation was available but sparse, so the game's own assemblies were the main source of truth.

**Limitations.** The simulator abstracts away PlateUp!'s recipes, walking time, multiplayer and the exact customer-group mechanics; the results compare policies in the simulator and say little about live play. Only 5 training runs per setting; results for `hard` have high variance between runs (−35 to +3 for `coarse`).

**Future directions.** (a) A finer patience feature or function approximation (a linear model over the same features) to test the "state too coarse" hypothesis under load. (b) A second source of difficulty where urgency-based rules should fail (for example several different recipes with different cook times). (c) Running the mod in the game and comparing live snapshots with simulator assumptions.

**Advice for future students.** Build a fast simulator first so you can run many seeds; evaluate every method on the same held-out seeds; tune your baseline before concluding the learner is weak; and write down hypotheses so that you notice when the data contradict them.

## 9. Learning, implementation and attribution

* **Learned beyond the course:** semi-MDP formulation and γ^duration discounting; designing small state abstractions for tabular RL and their failure modes; paired evaluation on common random seeds; random search for hyperparameters; Unity ECS and PlateUp!'s mod architecture; reading .NET metadata to find an API.
* **Time spent:** about 35 hours up to the milestone report (proposal and formulation about 5 h, background learning about 10 h, simulator and baselines about 10 h, experiments and analysis about 6 h, modding feasibility about 4 h). **TODO: add the hours spent since December 4 (greedy tuning, stage-count state, five-seed experiments, documentation study, this report).**
* **Implemented:** the simulator, four policies, the Q-learning trainer, the evaluation, tuning, ablation and plotting scripts, 13 unit tests, the C# state-dump mod and the Python live recommender (repository folder `CS4100 AI Sous Chef`). Only the Python standard library is needed to run experiments; matplotlib is used for figures and the `markdown` package for building PDFs.
* **AI assistance.** **TODO (Ava): write this paragraph. State exactly what you wrote, reviewed and verified yourself and what the AI tool did, and check it against the course's policy on AI tools.**

## 10. Remaining work for the final report

| item | status |
|---|---|
| Load the mod in the game; confirm it loads and read real item IDs and `CPatience` units | TODO (needs the game to be launched) |
| Optional extra experiment: finer patience feature for Q-learning under load, or a longer run with a lower exploration floor, to test the explanations in Section 6 | TODO, small |
| Add hours since the milestone, write the AI-assistance paragraph, and add the references | TODO |
| Proofread, update figures and tables if experiments change | TODO |

## References

**TODO (Ava): add the references.**

## Appendix A. All Q-learning designs

(Mean over 5 training runs; reward on the 300 test episodes; "served" and "abandoned" are orders per episode; |Q| is the mean number of visited states.)

| level | design (state, γ) | reward | min–max over runs | served | abandoned | mean visited states |
|---|---|---|---|---|---|---|
| easy | coarse, 0.97 | 310.2 | 308.8 – 311.4 | 22.1 | 0.0 | 460 |
| easy | coarse, 0.995 | 297.7 | 286.5 – 305.3 | 21.6 | 0.0 | 452 |
| easy | rich, 0.97 | 310.3 | 307.2 – 312.3 | 22.1 | 0.0 | 478 |
| easy | rich, 0.995 | 297.4 | 287.1 – 305.7 | 21.6 | 0.1 | 443 |
| easy | rich_counts, 0.97 | 311.1 | 310.0 – 311.8 | 22.1 | 0.0 | 639 |
| easy | rich_counts, 0.995 | 306.6 | 305.8 – 307.8 | 22.0 | 0.0 | 599 |
| medium | coarse, 0.97 | 402.8 | 401.1 – 404.5 | 30.2 | 0.4 | 464 |
| medium | coarse, 0.995 | 389.8 | 379.4 – 393.6 | 29.5 | 0.4 | 462 |
| medium | rich, 0.97 | 404.0 | 401.4 – 405.7 | 30.3 | 0.4 | 533 |
| medium | rich, 0.995 | 382.6 | 366.9 – 392.5 | 29.2 | 0.6 | 497 |
| medium | rich_counts, 0.97 | 402.7 | 399.9 – 403.9 | 30.2 | 0.4 | 715 |
| medium | rich_counts, 0.995 | 390.7 | 386.3 – 395.2 | 29.6 | 0.4 | 672 |
| rush | coarse, 0.97 | 297.4 | 275.7 – 307.3 | 28.3 | 6.7 | 455 |
| rush | coarse, 0.995 | 280.9 | 239.9 – 293.8 | 27.5 | 7.2 | 452 |
| rush | rich, 0.97 | 305.0 | 299.3 – 311.8 | 28.7 | 6.0 | 564 |
| rush | rich, 0.995 | 253.7 | 182.0 – 302.8 | 26.1 | 8.3 | 543 |
| rush | rich_counts, 0.97 | 296.2 | 285.2 – 305.4 | 28.2 | 6.3 | 755 |
| rush | rich_counts, 0.995 | 274.5 | 225.4 – 305.9 | 27.1 | 7.2 | 735 |
| hard | coarse, 0.97 | −11.2 | −34.9 – 2.6 | 11.9 | 17.6 | 200 |
| hard | coarse, 0.995 | −20.2 | −59.9 – 6.5 | 11.5 | 18.0 | 205 |
| hard | rich, 0.97 | −242.7 | −255.5 – −218.4 | 0.5 | 26.8 | 222 |
| hard | rich, 0.995 | −108.4 | −151.7 – −80.6 | 7.0 | 21.3 | 227 |
| hard | rich_counts, 0.97 | −62.4 | −88.7 – −47.5 | 9.4 | 19.7 | 315 |
| hard | rich_counts, 0.995 | −75.5 | −97.6 – −57.1 | 8.7 | 20.2 | 331 |

## Appendix B. Tuned greedy weights

| level | w_serve | w_cook | w_prep | w_wash | w_urgency | w_wash_blocked | reward on tuning seeds (hand-set → tuned) |
|---|---|---|---|---|---|---|---|
| hand-set | 3.0 | 2.0 | 1.0 | 0.5 | 4.0 | 3.0 | n/a |
| easy | 5.07 | 4.55 | 2.52 | 1.04 | 5.11 | 3.24 | 309.3 → 310.5 |
| medium | 5.07 | 4.55 | 2.52 | 1.04 | 5.11 | 3.24 | 404.0 → 407.4 |
| rush | 1.98 | 5.81 | 5.55 | 2.34 | 7.2 | 5.45 | 305.7 → 324.8 |
| hard | 5.7 | 3.48 | 2.7 | 2.64 | 9.96 | 7.34 | 7.4 → 7.4 |
