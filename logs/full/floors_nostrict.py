"""Run scripts/commitment_floors.py with Inspect's `strict_tools=False`.

Inspect's openai-api provider marks every tool `strict: true`. The LiteLLM
routes for luna and sol enforce strict schemas and reject submit_move, whose
`your_chance`/`taker`/`payment` fields are optional (HTTP 500,
invalid_function_parameters). The Claude routes ignore the flag. Same script,
same prompts, same tools; only the transport flag differs. Usage: as the script.
"""
import asyncio, importlib.util, sys
from pathlib import Path
from inspect_ai.model import get_model
spec = importlib.util.spec_from_file_location("commitment_floors", Path(__file__).resolve().parents[2] / "scripts" / "commitment_floors.py")
floors = importlib.util.module_from_spec(spec); spec.loader.exec_module(floors)
floors.get_model = lambda name: get_model(name, strict_tools=False)
sys.argv[0] = "commitment_floors.py"
asyncio.run(floors.main())
