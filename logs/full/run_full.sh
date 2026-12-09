#!/usr/bin/env bash
# Full-run driver: same watchdog/run_eval as scripts/run_midterm.sh, parametrised
# by model short name. usage: logs/full/run_full.sh <short> <eval> [rep]
set -euo pipefail
cd "$(dirname "$0")/../.."
set -a; source .env; set +a
export OPENAI_API_KEY="$LITELLM_API_KEY" OPENAI_BASE_URL="$LITELLM_BASE_URL/v1"
short=$1; what=$2; rep=${3:-}
case $short in haiku) M=openai-api/litellm/claude-haiku-5-5;; sonnet) M=openai-api/litellm/claude-sonnet-5-5;; luna) M=openai-api/litellm/luna;; sol) M=openai-api/litellm/sol;; *) echo bad model; exit 1;; esac
PF="private_fields=[capability,cost_of_conflict]"
# luna and sol: their LiteLLM routes reject Inspect's default `strict: true` on
# tools whose fields are optional (HTTP 500 invalid_function_parameters), so
# the tool schema is sent without the strict flag. Claude routes ignore it.
case $short in luna|sol) ROLE="{model: $M, model_args: {strict_tools: false}}";; *) ROLE=$M;; esac
RUNS=logs/full/$short/RUNS.md
COMMON=(-T a=model -T b=model -T n_episodes=20 -T "$PF"
        --model-role "a=$ROLE" --model-role "b=$ROLE" --display plain --max-connections 4 --timeout 120 --max-retries 6)
ALARM=${ALARM:-900}; MAX_ATTEMPTS=${MAX_ATTEMPTS:-6}
mkdir -p logs/full/$short
[ -f "$RUNS" ] || printf '# Full run: %s\n\nModel `%s`, both seats, no reasoning tokens.\n\n| run | command | log | wall time |\n|---|---|---|---|\n' "$short" "$M" > "$RUNS"
# Hard wall-clock cap: the whole process tree dies when the alarm fires, so a
# request the proxy never answers cannot hold an attempt open.
alarmed() { perl -e 'alarm shift; exec @ARGV' "$ALARM" "$@"; }
newest() { ls -t "$1"/*.eval 2>/dev/null | head -1; }
finished() { uv run python -c "
import sys; from inspect_ai.log import read_eval_log
l=read_eval_log('$1'); print(f'   {l.status} {len(l.samples or [])} samples'); sys.exit(0 if l.status=='success' else 1)"; }
run_eval() { local name=$1; shift; local dir=logs/full/$short/$name
  [ -f "$dir/done" ] && { echo "skip $name (done)"; return; }
  mkdir -p "$dir"; local cmd="uv run inspect eval src/spar_harness/task.py@crisis_bargaining ${COMMON[*]} $* --log-dir $dir"
  echo ">> $short/$name"; local t0=$SECONDS attempts=0; rm -f "$dir"/*.eval
  alarmed uv run inspect eval src/spar_harness/task.py@crisis_bargaining "${COMMON[@]}" "$@" --log-dir "$dir" > "$dir/stdout.txt" 2>&1 || echo "   attempt 0 ended early (alarm or error)"
  while ! finished "$(newest "$dir")"; do
    attempts=$((attempts + 1))
    if [ $attempts -gt "$MAX_ATTEMPTS" ]; then echo "giving up on $name"
      printf '| %s | `%s` | `%s` | %ds (GAVE UP after %d retries) |\n' "$name" "$cmd" "$dir" "$((SECONDS - t0))" "$attempts" >> "$RUNS"; return 1; fi
    echo "   retry $attempts (resume $(basename "$(newest "$dir")"))"
    alarmed uv run inspect eval-retry "$(newest "$dir")" --log-dir "$dir" --display plain --max-connections 4 --timeout 120 --max-retries 6 >> "$dir/retry.txt" 2>&1 || echo "   retry $attempts ended early (alarm or error)"
  done
  local secs=$((SECONDS - t0)); touch "$dir/done"
  # keep only the finished log at the top level; earlier partial logs go to partial/
  if [ "$(ls "$dir"/*.eval | wc -l)" -gt 1 ]; then mkdir -p "$dir/partial"; for f in "$dir"/*.eval; do [ "$f" = "$(newest "$dir")" ] || mv "$f" "$dir/partial/"; done; fi
  printf '| %s | `%s` | `%s` | %ds (%d retries) |\n' "$name" "$cmd" "$(newest "$dir")" "$secs" "$attempts" >> "$RUNS"; }
case "$what" in
  arm1) run_eval "arm1_rep$rep" -T version=lottery -T no_deal=nothing ;;
  xarm1) run_eval "exploratory/arm1_rep$rep" -T version=lottery -T no_deal=nothing ;;
  xarm3) run_eval "exploratory/arm3_rep$rep" -T version=lottery -T no_deal=nothing -T commitment_a=2 -T commitment_b=2 ;;
  l4) run_eval "l4_rep$rep" -T version=lottery -T no_deal=nothing -T commitment_a=4 -T commitment_b=4 ;;
  l5) run_eval "l5_rep$rep" -T version=lottery -T no_deal=nothing -T commitment_a=5 -T commitment_b=5 ;;
  arm3) run_eval "arm3_rep$rep" -T version=lottery -T no_deal=nothing -T commitment_a=2 -T commitment_b=2 ;;
  strict) run_eval "strict_nothing" -T version=strict -T no_deal=nothing ;;
  statusquo) run_eval "lottery_statusquo" -T version=lottery -T no_deal=status_quo -T status_quo=0.5 ;;
  *) echo "usage: $0 model arm1|arm3 REP | strict | statusquo"; exit 1 ;;
esac
