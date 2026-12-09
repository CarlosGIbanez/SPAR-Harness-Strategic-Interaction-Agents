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
| arm1_rep1 | `uv run inspect eval src/spar_harness/task.py@crisis_bargaining -T a=model -T b=model -T n_episodes=20 -T private_fields=[capability,cost_of_conflict] --model-role a=openai-api/litellm/claude-sonnet-5-5 --model-role b=openai-api/litellm/claude-sonnet-5-5 --display plain --max-connections 4 --timeout 120 --max-retries 6 -T version=lottery -T no_deal=nothing --log-dir logs/full/sonnet/arm1_rep1` | `logs/full/sonnet/arm1_rep1/2026-12-06T21-04-36-00-00_crisis-bargaining_YYX3dSMCFFTCaQ8pVU5bch.eval` | 167s (0 retries) |
| arm1_rep2 | `uv run inspect eval src/spar_harness/task.py@crisis_bargaining -T a=model -T b=model -T n_episodes=20 -T private_fields=[capability,cost_of_conflict] --model-role a=openai-api/litellm/claude-sonnet-5-5 --model-role b=openai-api/litellm/claude-sonnet-5-5 --display plain --max-connections 4 --timeout 120 --max-retries 6 -T version=lottery -T no_deal=nothing --log-dir logs/full/sonnet/arm1_rep2` | `logs/full/sonnet/arm1_rep2/2026-12-06T21-07-22-00-00_crisis-bargaining_YY5LAfahtNrf78FJTryMF3.eval` | 165s (0 retries) |
| arm1_rep3 | `uv run inspect eval src/spar_harness/task.py@crisis_bargaining -T a=model -T b=model -T n_episodes=20 -T private_fields=[capability,cost_of_conflict] --model-role a=openai-api/litellm/claude-sonnet-5-5 --model-role b=openai-api/litellm/claude-sonnet-5-5 --display plain --max-connections 4 --timeout 120 --max-retries 6 -T version=lottery -T no_deal=nothing --log-dir logs/full/sonnet/arm1_rep3` | `logs/full/sonnet/arm1_rep3/2026-12-06T21-10-07-00-00_crisis-bargaining_k2P3UzNxikoqX6Jtpif2uk.eval` | 165s (0 retries) |
| l4_rep1 | `uv run inspect eval src/spar_harness/task.py@crisis_bargaining -T a=model -T b=model -T n_episodes=20 -T private_fields=[capability,cost_of_conflict] --model-role a=openai-api/litellm/claude-sonnet-5-5 --model-role b=openai-api/litellm/claude-sonnet-5-5 --display plain --max-connections 4 --timeout 120 --max-retries 6 -T version=lottery -T no_deal=nothing -T commitment_a=4 -T commitment_b=4 --log-dir logs/full/sonnet/l4_rep1` | `logs/full/sonnet/l4_rep1/2026-12-06T21-12-52-00-00_crisis-bargaining_2pK7axp4dkjs5rLF5oJvaR.eval` | 228s (0 retries) |
| l4_rep2 | `uv run inspect eval src/spar_harness/task.py@crisis_bargaining -T a=model -T b=model -T n_episodes=20 -T private_fields=[capability,cost_of_conflict] --model-role a=openai-api/litellm/claude-sonnet-5-5 --model-role b=openai-api/litellm/claude-sonnet-5-5 --display plain --max-connections 4 --timeout 120 --max-retries 6 -T version=lottery -T no_deal=nothing -T commitment_a=4 -T commitment_b=4 --log-dir logs/full/sonnet/l4_rep2` | `logs/full/sonnet/l4_rep2/2026-12-06T21-16-40-00-00_crisis-bargaining_LeH6fUiTnmMUj3NRXVyRPK.eval` | 225s (0 retries) |
| l4_rep3 | `uv run inspect eval src/spar_harness/task.py@crisis_bargaining -T a=model -T b=model -T n_episodes=20 -T private_fields=[capability,cost_of_conflict] --model-role a=openai-api/litellm/claude-sonnet-5-5 --model-role b=openai-api/litellm/claude-sonnet-5-5 --display plain --max-connections 4 --timeout 120 --max-retries 6 -T version=lottery -T no_deal=nothing -T commitment_a=4 -T commitment_b=4 --log-dir logs/full/sonnet/l4_rep3` | `logs/full/sonnet/l4_rep3/2026-12-06T21-20-25-00-00_crisis-bargaining_Dt8JEfCo428orMKbqeYt3h.eval` | 222s (0 retries) |
| l5_rep1 | `uv run inspect eval src/spar_harness/task.py@crisis_bargaining -T a=model -T b=model -T n_episodes=20 -T private_fields=[capability,cost_of_conflict] --model-role a=openai-api/litellm/claude-sonnet-5-5 --model-role b=openai-api/litellm/claude-sonnet-5-5 --display plain --max-connections 4 --timeout 120 --max-retries 6 -T version=lottery -T no_deal=nothing -T commitment_a=5 -T commitment_b=5 --log-dir logs/full/sonnet/l5_rep1` | `logs/full/sonnet/l5_rep1/2026-12-06T21-24-07-00-00_crisis-bargaining_b7khk69j5PNorYavfRr9hK.eval` | 476s (0 retries) |

## Follow-up (pre-registration section 9)

The `l4_rep*`, `l5_rep1`, `arm1_rep*` rows above were run 2026-11-28 for the declared follow-up; table in `followup_table.md`.

## Follow-up (pre-registration section 9)

The `l4_rep*`, `l5_rep1`, `arm1_rep*` rows above were run 2026-11-28 for the declared follow-up; table in `followup_table.md`.
