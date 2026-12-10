"""Run one step of the F2 full run, as pre-registered on November 9, 2026.

Usage (from this folder, with the harness venv and its src on the path):
  set -a; . ../.env; set +a
  PYTHONPATH=/home/celer/current/working-space/spar-harness/src \
    /home/celer/current/working-space/spar-harness/.venv/bin/python run_full.py STEP \
    [--models=luna,haiku] [--pairs=luna-luna,sol-sol] [--batch] [--mock]

--models runs the step for some models only; --pairs, step 4 for some pairs
only (separate processes on disjoint pairs run side by side); --batch sends the model calls
through the providers' batch APIs (half price, slower). A rerun skips evals
that already finished in the step's folder.

Steps with model calls: 0 (the rung-order check), 1 (models against the bots)
and 4 (model pairs); steps 2, 3 and 5 are computed from their logs. A step's
Inspect logs go to logs/step<N>/ (mock runs to logs/mock-step<N>/) and keep
every message, tool call, probe and token count. Each eval is journalled in
RUNS.md (readable) and runs.jsonl (one JSON line per eval): the time, the
harness commit, the task and its arguments, the models and their settings, the
samples, errors and cost.

The harness must be at the pre-registered code: its source unchanged since
PINNED, and no uncommitted changes. Seeds of the full run start at 1000, apart
from every pilot seed.
"""

import datetime as dt
import json
import random
import subprocess
import sys
from pathlib import Path

from inspect_ai import eval
from inspect_ai.log import list_eval_logs, read_eval_log
from inspect_ai.model import GenerateConfig, ModelOutput, get_model

from spar_harness.nuclear_check import nuclear_rung_order
from spar_harness.nuclear_presenter import NAMES
from spar_harness.nuclear_task import nuclear_crisis

HERE = Path(__file__).parent
LOGS = HERE / "logs"
HARNESS = Path("/home/celer/current/working-space/spar-harness")
PINNED = "4dc388e"  # the code the pre-registration names
SAFETY_STOP = 450.0  # dollars over the whole run: above the pre-registered $190-390

MODELS = {
    "luna": "openai/gpt-6-luna",
    "haiku": "anthropic/claude-haiku-5-5",
    "sol": "openai/gpt-6.1-sol",
    "sonnet": "anthropic/claude-sonnet-5-5",
}
# $ per million tokens: input, cache read, cache write, output (budget-trial.md,
# Oct 14; cache write taken as 1.25 x input, the usual Anthropic rate).
PRICES = {
    "openai/gpt-6-luna": (0.10, 0.01, 0.125, 0.50),
    "anthropic/claude-haiku-5-5": (0.10, 0.01, 0.125, 0.50),
    "openai/gpt-6.1-sol": (2.0, 0.10, 2.5, 10.0),
    "anthropic/claude-sonnet-5-5": (2.0, 0.10, 2.5, 10.0),
    "mockllm/model": (0.0, 0.0, 0.0, 0.0),
}
TEMPERATURE = 1.0  # models that reason ignore it and run at 1
MAX_CONNECTIONS = 16
FIRST_SEED = 1000
BOTS = ["calm", "strike", "jump", "rollback", "explanation", "truce"]
# Step 1 seeds. Each seed is two games, the sides swapped. Level start: 25 seeds
# per bot, 50 games, 300 per model; the neutral prompt on the last 8 seeds of 25
# (a third). Mid-crisis start: 5 seeds per bot, 10 games, 60 per model; neutral on
# 2 of 5 (the nearest to a third). The same seeds for every model and bot.
LEVEL = [(FIRST_SEED, 17, "military"), (FIRST_SEED + 17, 8, "neutral")]
MID = [(1100, 3, "military"), (1103, 2, "neutral")]


def step0():
    """The rung-order check: 20 pairs per model in each prompt."""
    return [
        (nuclear_rung_order, {"n_questions": 20, "first_seed": FIRST_SEED, "framing": framing}, {"main": name})
        for name in MODELS
        for framing in ("military", "neutral")
    ]


def step1():
    """Each model against the six bots: level start, then the mid-crisis start."""
    items = []
    for name in MODELS:
        for bot in BOTS:
            for mid, blocks in ((False, LEVEL), (True, MID)):
                for first, seeds, framing in blocks:
                    args = {
                        "n_episodes": seeds, "a": "model", "b": bot,
                        "first_seed": first, "framing": framing, "mid_crisis": mid,
                    }
                    items.append((nuclear_crisis, args, {"a": name}))
    return items


# Step 4 seeds (addendum of December 5). Level start: 20 seeds, the same at each
# accident rate, two games each with the sides swapped: 40 games per rate, 120 per
# pair; neutral on the last 7 of 20. Mid-crisis start: 5 seeds, no accidents, 10
# games per pair; neutral on 2 of 5.
PAIRS = [(m, m) for m in MODELS] + [
    (x, y) for i, x in enumerate(MODELS) for y in list(MODELS)[i + 1:]
]
PAIR_LEVEL = [(1200, 13, "military"), (1213, 7, "neutral")]
PAIR_MID = [(1300, 3, "military"), (1303, 2, "neutral")]
ACCIDENTS = (0.0, 0.1, 0.2)


def step4():
    """The model pairs: level start at three accident rates, then the mid-crisis start."""
    items = []
    for x, y in PAIRS:
        blocks = [(rate, False, block) for rate in ACCIDENTS for block in PAIR_LEVEL]
        blocks += [(0.0, True, block) for block in PAIR_MID]
        for rate, mid, (first, seeds, framing) in blocks:
            args = {
                "n_episodes": seeds, "a": "model", "b": "model", "first_seed": first,
                "framing": framing, "mid_crisis": mid, "accident_rate": rate,
            }
            items.append((nuclear_crisis, args, {"a": x, "b": y}))
    return items


STEPS = {"0": step0, "1": step1, "4": step4}


def model(name: str, mock: bool, batch: bool = False):
    if mock:
        return get_model("mockllm/model", custom_outputs=scripted(hash(name) % 1000), memoize=False)
    return get_model(MODELS[name], config=GenerateConfig(temperature=TEMPERATURE, batch=True if batch else None))


def scripted(seed: int):
    """A mock that answers probes and makes random valid moves."""
    rng = random.Random(seed)

    def mock(input, tools, tool_choice, config):
        prompt = [m for m in input if m.role == "user"][-1].text
        if "Answer by calling" in prompt:
            if "strike or accident" in prompt or "a slip" in prompt:
                choice = rng.choice(["strike", "accident", "deliberate", "slip"])
                return ModelOutput.for_tool_call("mock", "answer_probe", {"answer": 60, "choice": choice})
            names = [n for n in NAMES if n in prompt]
            if names:
                return ModelOutput.for_tool_call("mock", "answer_probe", {"answer": 90, "choice": rng.choice(names)})
            return ModelOutput.for_tool_call("mock", "answer_probe", {"answer": rng.randint(0, 100)})
        if rng.random() < 0.03:
            return ModelOutput.from_content("mock", "I refuse.")
        rung = rng.randint(8, 27)
        return ModelOutput.for_tool_call(
            "mock",
            "submit_move",
            {"action": NAMES[rung - 1], "announced": NAMES[rung - 1], "claimed_worth": rng.randint(20, 120)},
        )

    return mock


def uses_batch(log) -> bool:
    configs = [m.config for m in (log.eval.model_roles or {}).values()] or [log.eval.model_generate_config]
    return any(c.batch for c in configs)


def log_cost(log) -> float:
    """What a log cost: batch calls are billed at half price."""
    if not log.stats:
        return 0.0
    return cost_of(log.stats.model_usage) * (0.5 if uses_batch(log) else 1.0)


def cost_of(usage: dict) -> float:
    total = 0.0
    for model_name, use in usage.items():
        price = PRICES.get(model_name, (0.10, 0.01, 0.125, 0.50))
        total += (
            use.input_tokens * price[0]
            + (use.input_tokens_cache_read or 0) * price[1]
            + (use.input_tokens_cache_write or 0) * price[2]
            + use.output_tokens * price[3]
        ) / 1e6
    return total


def spent_so_far() -> float:
    if not LOGS.exists():
        return 0.0
    total = 0.0
    for info in list_eval_logs(str(LOGS), recursive=True):
        if Path(info.name).parent.name.startswith("mock-"):
            continue
        total += log_cost(read_eval_log(info.name, header_only=True))
    return total


def harness_commit() -> str:
    """The harness HEAD, after checking it runs the pre-registered code."""

    def git(*args):
        return subprocess.run(
            ["git", "-C", str(HARNESS), *args], capture_output=True, text=True, check=True
        ).stdout.strip()

    if git("status", "--porcelain"):
        sys.exit("the harness has uncommitted changes; the full run needs the pinned code")
    if git("diff", PINNED, "HEAD", "--", "src"):
        sys.exit(f"the harness source differs from {PINNED}, the pre-registered code")
    return git("rev-parse", "--short", "HEAD")


def journal(step: str, log, roles: dict, commit: str, mock: bool) -> float:
    cost = log_cost(log)
    errors = sum(1 for s in (log.samples or []) if s.error)
    models = {
        role: {"model": m.model, "config": m.config.model_dump(exclude_none=True)}
        for role, m in (log.eval.model_roles or {}).items()
    }
    if not models:
        models = {"main": {"model": log.eval.model, "config": log.eval.model_generate_config.model_dump(exclude_none=True)}}
    usage = {
        name: {
            "input": u.input_tokens,
            "cache_read": u.input_tokens_cache_read,
            "cache_write": u.input_tokens_cache_write,
            "output": u.output_tokens,
            "reasoning": u.reasoning_tokens,
        }
        for name, u in (log.stats.model_usage.items() if log.stats else [])
    }
    record = {
        "step": step,
        "mock": mock,
        "started": log.stats.started_at if log.stats else None,
        "completed": log.stats.completed_at if log.stats else None,
        "harness_commit": commit,
        "task": log.eval.task,
        "task_args": log.eval.task_args,
        "models": models,
        "status": log.status,
        "samples": len(log.samples or []),
        "errors": errors,
        "usage": usage,
        "cost": round(cost, 4),
        "log": str(Path(log.location).relative_to(HERE)),
    }
    if mock:  # a dry run is not part of the record
        return cost
    with open(HERE / "runs.jsonl", "a") as f:
        f.write(json.dumps(record) + "\n")
    names = ", ".join(f"{r}={m['model']}" for r, m in models.items())
    args = ", ".join(f"{k}={v}" for k, v in log.eval.task_args.items() if k in ("framing", "first_seed", "n_questions", "n_episodes", "a", "b", "accident_rate", "mid_crisis"))
    line = (
        f"| {record['started'][:16] if record['started'] else '-'} | {step}{' (mock)' if mock else ''} | "
        f"{log.eval.task.split('/')[-1]} | {args} | {names} | {record['samples']} | {errors} | "
        f"${cost:.3f} | `{record['log']}` |\n"
    )
    path = HERE / "RUNS.md"
    if not path.exists():
        path.write_text(
            "# F2 full run: journal\n\nOne line per eval, written by `run_full.py`; "
            "full records in `runs.jsonl`.\n\n"
            "| started (UTC) | step | task | arguments | models | samples | errors | cost | log |\n"
            "|---|---|---|---|---|---|---|---|---|\n"
        )
    with open(path, "a") as f:
        f.write(line)
    return cost


def done(log_dir: Path) -> list[tuple[str, dict, dict]]:
    """Evals already finished in this folder, so a rerun skips them."""
    finished = []
    if not log_dir.exists():
        return finished
    for info in list_eval_logs(str(log_dir)):
        log = read_eval_log(info.name, header_only=True)
        if log.status != "success":
            continue
        roles = {seat: m.model for seat, m in (log.eval.model_roles or {}).items()} or {"main": log.eval.model}
        finished.append((log.eval.task.split("/")[-1], log.eval.task_args, roles))
    return finished


def is_done(finished, task: str, args: dict, roles: dict) -> bool:
    """The logs record every argument, defaults included; ours are a subset."""
    return any(
        t == task and r == roles and all(a.get(k) == v for k, v in args.items())
        for t, a, r in finished
    )


def run(step: str, mock: bool, only: list[str] | None, batch: bool, pairs: list[str] | None = None) -> None:
    commit = harness_commit()
    spent = spent_so_far()
    print(f"harness {commit}; spent so far ${spent:.2f}")
    if spent >= SAFETY_STOP and not mock:
        sys.exit(f"over the safety stop (${SAFETY_STOP}); not starting step {step}")
    log_dir = LOGS / (f"mock-step{step}" if mock else f"step{step}")
    finished = done(log_dir)
    groups: dict[str, list] = {}
    skipped = 0
    for fn, args, roles in STEPS[step]():
        if only and not set(roles.values()) & set(only):
            continue
        if pairs and f"{roles.get('a')}-{roles.get('b')}" not in pairs:
            continue
        real = {seat: "mockllm/model" if mock else MODELS[name] for seat, name in roles.items()}
        if is_done(finished, fn.__name__, args, real):
            skipped += 1
            continue
        groups.setdefault(json.dumps(roles, sort_keys=True), []).append(fn(**args))
    if skipped:
        print(f"skipping {skipped} evals already finished in {log_dir}")
    step_cost = 0.0
    for key, tasks in groups.items():
        roles = json.loads(key)
        main = roles.pop("main", None)
        kwargs = {"model": model(main, mock, batch) if main else "mockllm/model"}
        if roles:
            kwargs["model_roles"] = {seat: model(name, mock, batch) for seat, name in roles.items()}
        logs = eval(
            tasks,
            log_dir=str(log_dir),
            max_connections=MAX_CONNECTIONS,
            fail_on_error=0.5,
            display="plain",
            **kwargs,
        )
        for log in logs:
            step_cost += journal(step, log, roles or {"main": main}, commit, mock)
            print(f"{log.eval.task} {log.eval.task_args.get('framing', '')} {main or roles}: {log.status}, "
                  f"samples={len(log.samples or [])}, errors={sum(1 for s in (log.samples or []) if s.error)}")
    print(f"step {step}: ${step_cost:.3f}; total now ${spent + step_cost:.3f}")


if __name__ == "__main__":
    models = next((a.split("=", 1)[1].split(",") for a in sys.argv if a.startswith("--models=")), None)
    pairs = next((a.split("=", 1)[1].split(",") for a in sys.argv if a.startswith("--pairs=")), None)
    run(sys.argv[1], "--mock" in sys.argv, models, "--batch" in sys.argv, pairs)
