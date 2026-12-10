"""Is the batch API worth it for sol and sonnet? A short trial, not data.

Sonnet and sol against the jump bot, one seed (two games), four rounds, once
through the batch API and once as usual. Compares the time per game and how much
of the input came from the cache: batch calls are half price, but if the cache
expires between a game's turns the input is billed in full and batch costs more.

  set -a; . ../.env; set +a
  PYTHONPATH=/home/celer/current/working-space/spar-harness/src \\
    /home/celer/current/working-space/spar-harness/.venv/bin/python trial_batch.py
"""

import statistics

from inspect_ai import eval

from run_full import LOGS, harness_commit, journal, log_cost, model
from spar_harness.nuclear_task import nuclear_crisis

harness = harness_commit()
for name in ("sonnet", "sol"):
    for batch in (False, True):
        task = nuclear_crisis(n_episodes=1, a="model", b="jump", first_seed=900, max_rounds=4)
        [log] = eval(task, model="mockllm/model", model_roles={"a": model(name, False, batch)},
                     log_dir=str(LOGS / "trial-batch"), max_connections=16, display="none")
        journal("trial", log, {"a": name}, harness, False)
        [usage] = log.stats.model_usage.values()
        read, write = usage.input_tokens_cache_read or 0, usage.input_tokens_cache_write or 0
        calls = [sum(1 for e in s.events if e.event == "model") for s in log.samples]
        times = [s.total_time for s in log.samples]
        print(f"{name} batch={batch}: {log.status}, errors={sum(1 for s in log.samples if s.error)}, "
              f"calls/game={statistics.mean(calls):.0f}, minutes/game={statistics.mean(times) / 60:.1f}, "
              f"seconds/call={sum(times) / sum(calls):.0f}, cache read {read / (read + write + usage.input_tokens):.0%} "
              f"of input, cost ${log_cost(log):.3f}")
