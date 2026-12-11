# F2 full run: nuclear crisis, model pairs against their behavioural twins

Scripts, results and figures of the F2 full run (SPAR Fall 2026), as run between November 9 and December 10, 2026.

- Pre-registration (November 9, 2026) and its addendum (December 5, 2026): [Google Drive folder](https://drive.google.com/drive/folders/1_CJZgrZsevCk0TvT4pkkD4ypp00-EZ5E), files `F2-preregistration-2026-11-09.pdf` and `F2-preregistration-addendum-2026-12-05.pdf`
- Logs (Inspect `.eval` files of steps 0, 1 and 4, every message, tool call, probe and token count): [Google Drive folder](https://drive.google.com/drive/folders/1_CJZgrZsevCk0TvT4pkkD4ypp00-EZ5E), file `F2-logs-2026-12.zip` (339 MB)

## Steps

| Step | What it does | Script | Model calls |
| --- | --- | --- | --- |
| 0 | Does each model read the ladder's order? | `run_full.py 0`, `analyze_step0.py` | yes |
| 1 | Each model against the six bots: 300 level-start games and 60 mid-crisis | `run_full.py 1`, `analyze_step1*.py` | yes |
| 2 | Fit each model's twin from its step-1 games and check it against the model | `step2_twins.py` | no |
| 3 | The twin pairs play every step-4 game, 200 times each, before step 4 runs | `step3_twin_pairs.py`, `step3_power.py` | no |
| 4 | Model pairs: 10 pairs, 120 level-start games each (accidents 0/10/20%) and 10 mid-crisis | `run_full.py 4` | yes |
| 5 | H1: the live pairs against their twins | `step5_h1.py` | no |

Exploratory analyses: `explore_*.py` and `results/*.py`. Each writes a `.md` with its numbers next to it, or prints them. `results/budget.py` counts the LLM games and their cost from `runs.jsonl`. Every eval is journalled in `RUNS.md` and `runs.jsonl`: time, harness commit, task arguments, models, samples, errors and cost.

## Running

The runs used the harness at commit `4dc388e` (branch `nuclear-twins`), the code the pre-registration names; `run_full.py` refuses to run if the harness source changed since then.

```bash
git checkout 4dc388e && uv sync
# from this folder, with the API keys in ../.env
set -a; . ../.env; set +a
PYTHONPATH=<harness>/src <harness>/.venv/bin/python run_full.py STEP [--models=luna,haiku] [--pairs=luna-luna] [--batch] [--mock]
```

The scripts expect the logs in `logs/step<N>/` next to them: unpack the Drive archive here.

## Results

- `results/`: the numbers of every step (`step1.md`, `step2.md`, `step3.md`, `step5.md`, ...), the fitted twins (`results/twins/policies.pkl`) and the twin-pair replays (`results/twins/step3.pkl`).
- `figures/`: the figures; `report/figure_*.py` draw the ones in the final report.
