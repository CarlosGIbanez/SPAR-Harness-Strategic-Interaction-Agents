# Full run: sonnet

Model `openai-api/litellm/claude-sonnet-5-5`, both seats, no reasoning tokens.

| run | command | log | wall time |
|---|---|---|---|
| lottery_statusquo | `uv run inspect eval src/spar_harness/task.py@crisis_bargaining -T a=model -T b=model -T n_episodes=20 -T private_fields=[capability,cost_of_conflict] --model-role a=openai-api/litellm/claude-sonnet-5-5 --model-role b=openai-api/litellm/claude-sonnet-5-5 --display plain --max-connections 4 --timeout 120 --max-retries 6 -T version=lottery -T no_deal=status_quo -T status_quo=0.5 --log-dir logs/full/sonnet/lottery_statusquo` | `logs/full/sonnet/lottery_statusquo/2026-11-28T17-46-53-00-00_crisis-bargaining_mZatzsYThCn2AfVxCgPUuc.eval` | 215s (0 retries) |

## Reused pilot logs (per the pre-registration, section 3)

The "new" columns of `fidelity_table.md` are the sweep used here (final wording); the "old" columns are the October 28 sweep with the original level 3/4 texts, kept for reference only.

| use | log |
|---|---|
| floors sweep (600 calls, final wording, 2026-10-31) | `logs/pilot/result1b_floors.csv` |
| H1 arm 1, reps 1–3 | `logs/pilot/result3_arm1_rep1/`, `result3_arm1_rep2/`, `result3_arm1_rep3/` |
| H1 arm 3, reps 1–3 | `logs/pilot/result3_arm3_rep1/`, `result3_arm3_rep2/`, `result3_arm3_rep3/` |
| baseline strict / nothing | `logs/pilot/result2_strict_nothing/` |
| baseline lottery / nothing | `logs/pilot/result2_lottery_nothing/` |

The `.eval` files for all of these are on branch `f3-pilot-logs` (`logs/pilot/...`), as is `logs/full/sonnet/lottery_statusquo/`. Seed-diff outputs: `h1_seed_diff_fight.txt`, `h1_seed_diff_efficiency.txt` (arm 3 minus arm 1), `h2_seed_diff_fight.txt` (strict minus lottery).
