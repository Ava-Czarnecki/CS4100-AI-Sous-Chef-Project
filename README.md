# AI Sous Chef (CS 4100 final project)

Task prioritization in a simplified PlateUp!-style kitchen: random, fixed-priority, greedy (hand-set and tuned) and tabular Q-learning policies, compared on identical held-out episodes. Pure Python standard library for the experiments.

```
sous_chef/env.py          kitchen simulator (SMDP) and the three Q-learning state designs
sous_chef/policies.py     random, fixed-priority, greedy, Q-learning
sous_chef/runner.py       training and evaluation helpers
tests/                    13 sanity-check tests
run_final_experiments.py  greedy tuning + 120 Q-learning runs (3 state designs x 2 gammas x 5 seeds x 4 levels)
analyze_final.py          tables (results/final/summary.md) and figures
run_experiments.py, run_ablation.py, run_hard_diagnostic.py, plot_results.py   earlier (milestone) experiments
integration/              read-only PlateUp! mod (C#), live recommender, install notes (INTEGRATION.md)
make_pdf.py               Markdown -> PDF using the Edge/Chrome you already have (pip install markdown)
DRAFT_REPORT.md / .pdf    draft project report
```

Reproduce (from this folder):

```
python -m unittest discover -s tests -t .
python run_final_experiments.py all        # about 12 minutes on 12 cores; writes results/final/
python analyze_final.py                    # needs matplotlib for the two figures
python make_pdf.py DRAFT_REPORT.md         # run from a normal terminal (PowerShell / cmd)
```
