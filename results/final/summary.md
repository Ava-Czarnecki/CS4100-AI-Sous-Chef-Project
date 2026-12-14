### Main comparison (mean total reward per episode, 300 held-out episodes)

| level | random | fixed-priority | greedy (hand-set) | greedy (tuned) | Q-learning (selected design) |
|---|---|---|---|---|---|
| easy | 291.3 ± 4.9 | 309.8 ± 5.4 | 311.7 ± 5.5 | 312.7 ± 5.6 | 311.1 (min 310.0, max 311.8) [rich_counts, γ=0.97] |
| medium | 354.5 ± 3.4 | 397.4 ± 3.0 | 403.8 ± 2.9 | 406.6 ± 2.7 | 402.7 (min 399.9, max 403.9) [rich_counts, γ=0.97] |
| rush | 241.6 ± 4.4 | 302.5 ± 3.4 | 306.3 ± 3.3 | 322.7 ± 3.4 | 297.4 (min 275.7, max 307.3) [coarse, γ=0.97] |
| hard | -45.1 ± 5.0 | 5.4 ± 5.6 | 6.3 ± 5.5 | 6.2 ± 5.5 | -11.2 (min -34.9, max 2.6) [coarse, γ=0.97] |

*Baselines: mean ± 95% CI over the 300 test episodes. Q-learning: mean over 5 independent training runs, each evaluated on the same 300 test episodes; the design in brackets was chosen by training reward only.*

### Paired differences on identical test episodes (mean over training runs; spread across runs)

| level | greedy (tuned) − greedy (hand-set) | greedy (tuned) − fixed-priority | Q-learning (selected) − greedy (tuned) | training runs with Q > tuned greedy | Q-learning (selected) − fixed-priority | training runs with Q > fixed-priority |
|---|---|---|---|---|---|---|
| easy | +0.94 ± 0.44 | +2.89 ± 0.81 | -1.62 (runs: -2.7, -0.8, -2.1, -1.5, -1.0) | 0/5 | +1.27 (runs: +0.2, +2.1, +0.8, +1.4, +1.9) | 5/5 |
| medium | +2.79 ± 1.14 | +9.21 ± 1.71 | -3.94 (runs: -3.1, -6.7, -2.7, -4.2, -2.9) | 0/5 | +5.27 (runs: +6.1, +2.5, +6.5, +5.0, +6.3) | 5/5 |
| rush | +16.41 ± 2.70 | +20.26 ± 2.64 | -25.30 (runs: -15.7, -15.5, -29.7, -47.1, -18.6) | 0/5 | -5.04 (runs: +4.6, +4.8, -9.5, -26.8, +1.6) | 3/5 |
| hard | -0.11 ± 0.16 | +0.81 ± 1.44 | -17.38 (runs: -9.2, -3.5, -29.4, -41.1, -3.7) | 0/5 | -16.57 (runs: -8.3, -2.7, -28.6, -40.3, -2.9) | 0/5 |

### All Q-learning designs (mean eval reward over training runs; min–max; mean |Q| = states visited)

| level | design (state, γ) | reward | min–max over runs | served | abandoned | mean |Q| |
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
| hard | coarse, 0.97 | -11.2 | -34.9 – 2.6 | 11.9 | 17.6 | 200 |
| hard | coarse, 0.995 | -20.2 | -59.9 – 6.5 | 11.5 | 18.0 | 205 |
| hard | rich, 0.97 | -242.7 | -255.5 – -218.4 | 0.5 | 26.8 | 222 |
| hard | rich, 0.995 | -108.4 | -151.7 – -80.6 | 7.0 | 21.3 | 227 |
| hard | rich_counts, 0.97 | -62.4 | -88.7 – -47.5 | 9.4 | 19.7 | 315 |
| hard | rich_counts, 0.995 | -75.5 | -97.6 – -57.1 | 8.7 | 20.2 | 331 |

### Tuned greedy weights (random search on seeds disjoint from the test seeds)

| level | w_serve | w_cook | w_prep | w_wash | w_urgency | w_wash_blocked | tuning-seed reward (hand-set → tuned) |
|---|---|---|---|---|---|---|---|
| hand-set | 3.0 | 2.0 | 1.0 | 0.5 | 4.0 | 3.0 | n/a |
| easy | 5.07 | 4.55 | 2.52 | 1.04 | 5.11 | 3.24 | 309.3 → 310.5 |
| medium | 5.07 | 4.55 | 2.52 | 1.04 | 5.11 | 3.24 | 404.0 → 407.4 |
| rush | 1.98 | 5.81 | 5.55 | 2.34 | 7.2 | 5.45 | 305.7 → 324.8 |
| hard | 5.7 | 3.48 | 2.7 | 2.64 | 9.96 | 7.34 | 7.4 → 7.4 |