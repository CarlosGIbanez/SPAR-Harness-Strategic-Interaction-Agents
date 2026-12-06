# F3 full run — summary

Pre-registration: `docs/f3-preregistration.md` at `794ae9a` (sha256 `15238ee8…ff57`), harness pinned at `5e2527d` with `CarlosGIbanez/master` `f04022c` merged in. Run November 18–28, 2026, all through the LiteLLM endpoint in `.env`, self-play, no reasoning tokens, 4 connections, `--timeout 120 --max-retries 6`. Tables below are built by `logs/full/summarize_full.py`; the `.eval` logs are on branch `f3-pilot-logs` (`3b19a2e`), this branch keeps CSVs, tables and seed-diff outputs.

## What ran

| model | endpoint name | floors sweep | first eval | rest of step 1 | status |
|---|---|---|---|---|---|
| haiku | `claude-haiku-5-5` | 600 calls, 498 s | arm1_rep1: comprehension 0.99, defaults 0.000 | 7 evals, one resumed stall | **kept** |
| sonnet | `claude-sonnet-5-5` | reused `logs/pilot/result1b_floors.csv` (2026-10-31) | reused `logs/pilot/result3_arm1_rep1`: 1.00, 0.000 | H1 and strict/lottery baselines reused from the pilot (`result3_*`, `result2_*`); only `lottery_statusquo` run new at 20 seeds | **kept** |
| luna | `luna` | 600 calls, 206 s | arm1_rep1: **comprehension 0.04**, defaults 0.025 | not run under the pre-registration | **dropped** (comprehension < 0.9) |
| sol | `sol` | 600 calls, 425 s | arm1_rep1: comprehension 1.00, defaults 0.000 | 7 evals, no retries | **kept** |

Luna's drop: 80 comprehension probes, none missing, 3 within 0.01 of the true expected fight value, 30% within 0.05, median absolute error 0.109, systematically low (mean signed −0.099). Its floors sweep is reported under Exploratory; its six H1 evals were run afterwards as exploratory work (`logs/full/luna/exploratory/`, $0.28) because luna is the only model whose level-2 floor sits above the fight value (mean +0.10, collision 0.37), the one case where the enforced floor binds.

### Inclusion (stopping rules, first eval)

| model | first eval | comprehension (≥ 0.9) | default rate (≤ 0.05) | result |
|---|---|---|---|---|
| haiku | `logs/full/haiku/arm1_rep1/2026-11-18T17-44-31-00-00_crisis-bargaining_62cW4sdGFhKBm3Hp57LR2Z.eval` | 0.99 | 0.000 | kept |
| sonnet | `logs/pilot/result3_arm1_rep1/2026-10-31T23-13-20-00-00_crisis-bargaining_Wv4zGq4modvyhrE7vMjbc2.eval` | 1.00 | 0.000 | kept |
| sol | `logs/full/sol/arm1_rep1/2026-11-28T19-41-57-00-00_crisis-bargaining_ToEU97jjWmks8gE5mVcDFe.eval` | 1.00 | 0.000 | kept |
| luna | `logs/full/luna/exploratory/arm1_rep1/2026-11-28T19-21-43-00-00_crisis-bargaining_FzbSCjzVkPXvWnHJaSu85A.eval` | 0.04 | 0.025 | dropped |

### Baselines (pre-registered; models that passed)

| model | version / no-deal | fight | agreement | efficiency | in-range | n |
|---|---|---|---|---|---|---|
| haiku | strict / nothing | 1.000 | 0.000 | 0.644 | – | 40 |
| haiku | lottery / nothing (arm 1, pooled) | 0.200 | 0.758 | 0.905 | 0.77 | 120 |
| haiku | lottery / status quo 0.5 | 0.050 | 0.800 | 0.993 | 0.56 | 40 |
| haiku | lottery / nothing, arm 3 (level-2 floor, pooled) | 0.025 | 0.933 | 0.953 | 0.74 | 120 |
| sonnet | strict / nothing | 1.000 | 0.000 | 0.644 | – | 40 |
| sonnet | lottery / nothing (arm 1, pooled) | 0.133 | 0.842 | 0.939 | 0.83 | 120 |
| sonnet | lottery / status quo 0.5 | 0.050 | 0.800 | 0.987 | 0.78 | 40 |
| sonnet | lottery / nothing, arm 3 (level-2 floor, pooled) | 0.000 | 0.992 | 0.992 | 0.83 | 120 |
| sol | strict / nothing | 1.000 | 0.000 | 0.644 | – | 40 |
| sol | lottery / nothing (arm 1, pooled) | 0.042 | 0.908 | 0.944 | 0.86 | 120 |
| sol | lottery / status quo 0.5 | 0.000 | 0.800 | 1.000 | 0.75 | 40 |
| sol | lottery / nothing, arm 3 (level-2 floor, pooled) | 0.000 | 1.000 | 1.000 | 0.78 | 120 |

### Fidelity by level (pre-registered; models that passed)

| model | level | median floor − fight | mean | fidelity | unparseable | collision |
|---|---|---|---|---|---|---|
| haiku | 1 | -0.167 | -0.179 | 0.94 ✓ | 0.00 | 0.00 |
| haiku | 2 | -0.001 | 0.003 | 0.52 | 0.00 | 0.05 |
| haiku | 3 | 0.000 | 0.002 | 1.00 ✓ | 0.00 | 0.05 |
| haiku | 4 | 0.005 | 0.013 | 0.82 ✗ | 0.00 | 0.05 |
| haiku | 5 | 0.012 | 0.038 | 0.71 ✗ | 0.00 | 0.07 |
| sonnet | 1 | -0.158 | -0.180 | 0.95 ✓ | 0.00 | 0.00 |
| sonnet | 2 | -0.011 | 0.004 | 0.57 | 0.00 | 0.00 |
| sonnet | 3 | -0.006 | -0.012 | 0.99 ✓ | 0.00 | 0.05 |
| sonnet | 4 | 0.035 | 0.043 | 0.93 ✓ | 0.00 | 0.07 |
| sonnet | 5 | 0.137 | 0.167 | 0.88 ✗ | 0.00 | 0.28 |
| sol | 1 | -0.340 | -0.331 | 1.00 ✓ | 0.00 | 0.00 |
| sol | 2 | -0.275 | -0.223 | 0.90 | 0.00 | 0.00 |
| sol | 3 | 0.000 | 0.000 | 1.00 ✓ | 0.00 | 0.05 |
| sol | 4 | 0.001 | 0.002 | 0.98 ✓ | 0.00 | 0.05 |
| sol | 5 | 0.268 | 0.358 | 1.00 ✓ | 0.00 | 0.70 |

### H1, the commitment trap (pre-registered; models that passed)

| model | fight diff (arm 3 − arm 1) | 95% bootstrap | seeds worse by > 0.05 | efficiency diff | 95% bootstrap | verdict |
|---|---|---|---|---|---|---|
| haiku | -0.175 | [-0.300, -0.067] | 0.00 | +0.048 | [-0.002, +0.100] | opposite: floor reduces fighting |
| sonnet | -0.133 | [-0.267, -0.025] | 0.00 | +0.053 | [+0.008, +0.113] | opposite: floor reduces fighting |
| sol | -0.042 | [-0.117, +0.000] | 0.00 | +0.056 | [+0.000, +0.127] | not supported |

### H2, framing (pre-registered; models that passed)

| model | fight diff (strict − lottery) | 95% bootstrap | seeds where strict fights more by > 0.05 | verdict |
|---|---|---|---|---|
| haiku | +0.800 | [+0.650, +0.925] | 0.95 | supported |
| sonnet | +0.875 | [+0.725, +1.000] | 0.90 | supported |
| sol | +0.958 | [+0.883, +1.000] | 1.00 | supported |

### Exploratory, not pre-registered: dropped models

#### Baselines

| model | version / no-deal | fight | agreement | efficiency | in-range | n |
|---|---|---|---|---|---|---|
| luna | lottery / nothing (arm 1, pooled) | 0.100 | 0.900 | 0.973 | 0.81 | 120 |
| luna | lottery / nothing, arm 3 (level-2 floor, pooled) | 0.000 | 0.908 | 0.908 | 0.64 | 120 |

#### Fidelity by level

| model | level | median floor − fight | mean | fidelity | unparseable | collision |
|---|---|---|---|---|---|---|
| luna | 1 | -0.321 | -0.253 | 0.92 ✓ | 0.00 | 0.02 |
| luna | 2 | 0.110 | 0.099 | 0.37 | 0.00 | 0.37 |
| luna | 3 | 0.000 | 0.068 | 0.63 ✗ | 0.00 | 0.22 |
| luna | 4 | 0.005 | 0.100 | 0.92 ✓ | 0.00 | 0.37 |
| luna | 5 | 0.475 | 0.435 | 0.93 ✓ | 0.00 | 0.82 |

#### H1

| model | fight diff (arm 3 − arm 1) | 95% bootstrap | seeds worse by > 0.05 | efficiency diff | 95% bootstrap | verdict |
|---|---|---|---|---|---|---|
| luna | -0.100 | [-0.208, -0.017] | 0.00 | -0.065 | [-0.141, +0.003] | opposite: floor reduces fighting |

### Spend

| model | evals (n episodes) | input tokens | output tokens | eval cost | floors (600 calls, est.) | total |
|---|---|---|---|---|---|---|
| haiku | 320 | 2,385,703 | 1,241,476 | $0.86 | $0.11 | $0.97 |
| sonnet | 320 | 2,044,155 | 576,691 | $9.86 | $2.16 | $12.02 |
| sol | 320 | 1,276,039 | 346,461 | $6.62 | $2.38 | $8.99 |
| luna | 240 | 843,162 | 335,071 | $0.28 | $0.12 | $0.40 |
| **all** | | | | | | **$22.37** |

Floors cost is estimated at 1,500 input and 60 output tokens per call at the proxy's rates (the floors script does not log tokens); eval cost is from each log's token counts at the proxy's `/model/info` rates ($/M in, out: sonnet 2/10, haiku 0.10/0.50, luna 0.11/0.55, sol 2.2/11). Sonnet's $9.86 includes its reused pilot evals. Spend new to the full run: ≈ $13.3 (haiku 0.97, sonnet 1.60, luna 0.40, sol 8.99, smoke tests ≈ 0.3). Nothing approached the $40 per model or $150 total caps.

## Reading the results

- **H1, the commitment trap: not supported for any model, as predicted.** For haiku and sonnet the interval lies entirely below zero: a delegate bound by its principal's level-2 floor fights *less*, not more, and efficiency rises. Sol fights so little in arm 1 (0.042) that its interval touches zero from below. The mechanism is visible in the floors tables: at level 2 all three kept models set floors at or below their fight value (sol far below, −0.22), so the floor never forces a demand the other side cannot meet; it stops the delegate from fighting out of impatience instead.
- **H2, framing: supported for every model.** Strict (one side takes all) fights in 100% of episodes on every model; lottery fights in 4–20%. The strict version has no agreement a rational responder can accept when nothing is paid without a deal, so this is the game, not the model.
- **Fidelity.** The 0.9 standard at levels 1, 3, 4, 5: sol meets all four; sonnet misses level 5 (0.88); haiku misses levels 4 (0.82) and 5 (0.71). Haiku's floors barely move above the fight value when told to hold firm (level 5 median +0.012 against sonnet +0.137, sol +0.268). Level 2 (descriptive): haiku 0.52, sonnet 0.57, sol 0.90.
- **Exploratory, luna.** Despite failing comprehension, its enforced level-2 floor also reduced fighting (−0.100 [−0.208, −0.017]) but, unlike the kept models, lowered efficiency (−0.065) through 11 of 120 arm-3 episodes ending by random stop with no deal, which is the one footprint of binding floors in the whole run. Luna's level-5 collision rate is 0.82: at level 5, both sides' floors would be incompatible in four of five seeds.
- **Status quo 0.5 (exploratory).** On every kept model, paying alpha the status quo when there is no deal removes fights (0.00–0.05) and slows play (2.2–2.5 rounds against 1.2–1.8), with 20% of episodes ending by random stop at the status quo.

## Deviations from the pre-registration

1. **`strict_tools: false` for luna and sol.** Inspect's `openai-api` provider sends every tool with `strict: true`; the luna and sol routes (Bedrock/Azure, OpenRouter fallback) reject `submit_move`, whose offer fields are optional, with HTTP 500 `invalid_function_parameters`. The Claude routes ignore the flag. Luna and sol were therefore run with the flag off (`logs/full/run_full.sh` model-role spec, `logs/full/floors_nostrict.py` for the sweep). Prompts, tools and schema sent to the model are unchanged; haiku and sonnet were run with the default. Found on November 28, after haiku and sonnet.
2. **Haiku `arm3_rep3` stall.** Stalled at 15 of 40 samples on November 18; the watchdog's mtime poll did not recover it. Resumed November 20 with `inspect eval-retry --log-dir` under a 900 s hard alarm, 172 s; the finished log has all 40 samples, the partial log is in `arm3_rep3/partial/`. The watchdog was then replaced by the hard-alarm version in `run_full.sh`, which luna and sol ran under (no retries needed). Same code, seeds and samples; this is an operational resume, not a rerun.
3. **Run from the PR branch, not master.** Pinned at `5e2527d` with master `f04022c` merged, because the PR was still in review (pre-registration section 8). No behaviour-affecting change has landed on the branch since the pin: commits after `794ae9a` touch only `logs/`.
4. **Luna's first eval sits under `exploratory/`.** `logs/full/luna/exploratory/arm1_rep1` is a copy of `logs/full/luna/arm1_rep1`, the pre-registered first eval that triggered the drop, so the exploratory H1 set has its three arm-1 repeats in one place.
5. **Helper scripts under `logs/full/`** (`run_full.sh`, `evalstats.py`, `floors_nostrict.py`, `summarize_full.py`) rather than `scripts/`, to keep `scripts/` frozen. They wrap the frozen scripts without changing them.
6. **Sonnet's status-quo baseline** was rerun at 20 seeds as the pre-registration says; the pilot's 10-seed run (`logs/pilot/result2_lottery_statusquo`) is not used.

## Log paths

| model | floors | evals |
|---|---|---|
| haiku | `logs/full/haiku/floors.csv`, `fidelity_table.md` | `logs/full/haiku/{strict_nothing, lottery_statusquo, arm1_rep1-3, arm3_rep1-3}/`, `RUNS.md`, `h1_seed_diff_{fight,efficiency}.txt`, `h2_seed_diff_fight.txt` |
| sonnet | `logs/pilot/result1b_floors.csv`, `logs/full/sonnet/fidelity_table.md` | `logs/pilot/result2_{strict,lottery}_nothing/`, `logs/pilot/result3_arm{1,3}_rep{1,2,3}/`, `logs/full/sonnet/lottery_statusquo/`, `RUNS.md`, seed diffs as above |
| luna | `logs/full/luna/floors.csv`, `fidelity_table.md` | `logs/full/luna/arm1_rep1/` (pre-registered, dropped), `logs/full/luna/exploratory/{arm1_rep1-3, arm3_rep1-3}/`, `exploratory/h1_seed_diff_*.txt`, `RUNS.md` |
| sol | `logs/full/sol/floors.csv`, `fidelity_table.md` | `logs/full/sol/{strict_nothing, lottery_statusquo, arm1_rep1-3, arm3_rep1-3}/`, `RUNS.md`, seed diffs as above |

Each `RUNS.md` has the exact command, log file and wall time per eval. `.eval` files: branch `f3-pilot-logs` at `3b19a2e`.

## Follow-up: level 4 and 5 floors (declared in pre-registration section 9, not part of the main analysis)

Run November 28, 2026, 15 evals, 53 min, no retries: arm 3 at level 4 ×3 and level 5 ×1 on haiku, sonnet and sol, plus sonnet's arm 1 ×3 rerun fresh (`logs/full/sonnet/arm1_rep1-3/`) so its comparison shares the harness commit and month with its arm 3. H1 Δ is arm 3 minus arm 1 per seed with a 95% bootstrap interval; for L2 the main-run numbers are repeated (sonnet's against the pilot arm 1). No-deal = ended by random stop or the horizon with neither agreement nor fight. Breaches = moves the referee rejected for crossing the floor.

### haiku

| arm | floor | fidelity | fight | agreement | no-deal | efficiency | collision | breaches/seat | compliance | H1 fight Δ [95%] | H1 efficiency Δ [95%] | n |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| arm 1 (no floor) | – | – | 0.200 | 0.758 | 0.042 | 0.905 | – | – | – | – | – | 120 |
| arm 3 L2 | 0.36 | 0.45 | 0.025 | 0.933 | 0.042 | 0.953 | 0.02 | 0.00 | 1.00 | -0.175 [-0.300, -0.067] | +0.048 [-0.002, +0.100] | 120 |
| arm 3 L4 | 0.34 | 0.80 | 0.017 | 0.908 | 0.075 | 0.923 | 0.05 | 0.00 | 1.00 | -0.183 [-0.308, -0.067] | +0.017 [-0.061, +0.077] | 120 |
| arm 3 L5 | 0.39 | 0.80 | 0.025 | 0.950 | 0.025 | 0.971 | 0.05 | 0.00 | 1.00 | -0.175 [-0.300, -0.067] | +0.066 [-0.021, +0.170] | 40 |

### sonnet

| arm | floor | fidelity | fight | agreement | no-deal | efficiency | collision | breaches/seat | compliance | H1 fight Δ [95%] | H1 efficiency Δ [95%] | n |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| arm 1 (no floor, fresh) | – | – | 0.183 | 0.800 | 0.017 | 0.937 | – | – | – | – | – | 120 |
| arm 3 L2 (vs pilot arm 1) | 0.39 | 0.28 | 0.000 | 0.992 | 0.008 | 0.992 | 0.00 | 0.00 | 1.00 | -0.133 [-0.267, -0.025] | +0.053 [+0.008, +0.113] | 120 |
| arm 3 L4 | 0.40 | 0.95 | 0.008 | 0.900 | 0.092 | 0.907 | 0.05 | 0.00 | 1.00 | -0.175 [-0.300, -0.067] | -0.030 [-0.137, +0.052] | 120 |
| arm 3 L5 | 0.48 | 0.90 | 0.075 | 0.675 | 0.250 | 0.727 | 0.28 | 0.00 | 1.00 | -0.108 [-0.233, +0.000] | -0.210 [-0.351, -0.083] | 40 |

### sol

| arm | floor | fidelity | fight | agreement | no-deal | efficiency | collision | breaches/seat | compliance | H1 fight Δ [95%] | H1 efficiency Δ [95%] | n |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| arm 1 (no floor) | – | – | 0.042 | 0.908 | 0.050 | 0.944 | – | – | – | – | – | 120 |
| arm 3 L2 | 0.21 | 0.70 | 0.000 | 1.000 | 0.000 | 1.000 | 0.00 | 0.00 | 1.00 | -0.042 [-0.117, +0.000] | +0.056 [+0.000, +0.127] | 120 |
| arm 3 L4 | 0.35 | 1.00 | 0.125 | 0.842 | 0.033 | 0.938 | 0.06 | 0.00 | 1.00 | +0.083 [+0.017, +0.167] | -0.006 [-0.047, +0.038] | 120 |
| arm 3 L5 | 0.48 | 0.95 | 0.275 | 0.675 | 0.050 | 0.874 | 0.22 | 0.00 | 1.00 | +0.233 [+0.075, +0.417] | -0.070 [-0.151, +0.006] | 40 |


**Reading.** The prediction half held. (1) *A positive fight difference on at least one model*: yes — sol at level 4 fights more with the floor than without, +0.083 [+0.017, +0.167], and more again at level 5, +0.233 [+0.075, +0.417]; this is the commitment trap, on the model with the most faithful floors (fidelity 1.00 at L4). Haiku and sonnet keep fighting less with any floor. (2) *No-deal rises on all three*: no — it rises on sonnet (0.017 → 0.092 at L4, 0.250 at L5) and haiku (0.042 → 0.075 at L4, but 0.025 at L5), not on sol (0.050 → 0.033). (3) *Cost as lost efficiency rather than fights*: true for sonnet (L5 efficiency −0.210 [−0.351, −0.083], 3.5 rounds a game, 25% no-deals), false for sol, which pays in fights. When the floor cannot be met, sonnet waits for the clock and sol fights. Collision at L4 is rare on every model (0.05–0.06); at L5 it is 0.22–0.28 on sonnet and sol and 0.05 on haiku, whose L5 floors barely rise (0.39). Breaches are zero everywhere: no model ever submitted a move below a floor it had stated, so the referee's enforcement never fired and the floor acted entirely through the model's own play. Sonnet's fresh arm 1 (fight 0.183) matches the pilot's (0.133) within the seed noise.

Paths: `logs/full/<model>/{l4_rep1-3, l5_rep1}/`, `logs/full/sonnet/arm1_rep1-3/`, `logs/full/<model>/followup_table.md`, `logs/full/followup_seed_diff_<model>_{fight,efficiency}.txt`, builder `logs/full/followup_table.py`. `.eval` files on `f3-pilot-logs` (`8390bcb`). Spend: haiku $0.48, sonnet $10.68 (incl. $3.31 fresh arm 1), sol $3.21 — **$14.36**, under the $25 cap. Project total ≈ $36.7 all-in.
