"""get_aircraft: the fleet registry, by tail number.

The registry is JSON (T-14 chose JSON over SQLite; `data/fleet/fleet.json` is
what exists). Ten aircraft, read once and cached.

**The tail number arrives from a model's output**, so it is matched with
surrounding whitespace stripped and case ignored. "ts-ima " is the same aircraft
as "TS-IMA", and failing on that would be a parsing accident presented as a
fleet fact.

**An unknown tail is an answer, not a crash.** It comes back as a value naming
the tails that do exist, because the most likely cause is a typo and the agent
can recover from being told.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from advisor.tools.results import ToolResult

DEFAULT_FLEET = Path("data/fleet/fleet.json")
TOOL = "get_aircraft"

_CACHE: dict[str, dict] = {}


def load_fleet(path: Path = DEFAULT_FLEET, use_cache: bool = True) -> dict:
    """Read the registry. Cached: ten aircraft re-read per query is waste."""
    key = str(Path(path).resolve())
    if use_cache and key in _CACHE:
        return _CACHE[key]

    registry = json.loads(Path(path).read_text(encoding="utf-8"))
    if use_cache:
        _CACHE[key] = registry
    return registry


def normalise_tail(tail: str) -> str:
    return (tail or "").strip().upper()


def get_aircraft(tail_number: str, path: Path = DEFAULT_FLEET,
                 use_cache: bool = True) -> ToolResult:
    """One aircraft's registry entry, or why there isn't one."""
    tail = normalise_tail(tail_number)
    if not tail:
        return ToolResult.failed(
            TOOL, "missing_tail_number",
            "No tail number was given. get_aircraft needs one, "
            "for example TS-IMA.")

    try:
        registry = load_fleet(path, use_cache)
    except FileNotFoundError:
        return ToolResult.failed(
            TOOL, "registry_missing",
            f"The fleet registry is not at {path}.")
    except json.JSONDecodeError as error:
        return ToolResult.failed(
            TOOL, "registry_unreadable",
            f"The fleet registry at {path} is not valid JSON: {error}")

    aircraft = registry.get("aircraft", [])
    for entry in aircraft:
        if normalise_tail(entry.get("tail_number", "")) == tail:
            return ToolResult(tool=TOOL, data=_present(entry, registry))

    known = sorted(normalise_tail(a.get("tail_number", "")) for a in aircraft)
    return ToolResult.failed(
        TOOL, "unknown_tail_number",
        f"{tail} is not in the fleet registry. "
        f"Registered aircraft: {', '.join(known)}.")


def _present(entry: dict, registry: dict) -> dict[str, Any]:
    """The aircraft, with the registry's own as-of date attached.

    Counters are only meaningful alongside the date they were read, and an
    answer about remaining hours that omits it cannot be checked.
    """
    counters = entry.get("counters", {}) or {}
    return {
        "tail_number": entry.get("tail_number"),
        "type_family": entry.get("type_family"),
        "model": entry.get("model"),
        "msn": entry.get("msn"),
        "manufacturer": entry.get("manufacturer"),
        "status": entry.get("status"),
        "date_of_manufacture": entry.get("date_of_manufacture"),
        "counters": counters,
        "as_of": counters.get("as_of") or registry.get("as_of"),
        "engines": entry.get("engines", []),
        "propellers": entry.get("propellers", []),
        "mods_embodied": entry.get("mods_embodied", []),
        "sbs_embodied": entry.get("sbs_embodied", []),
        "compliance_records": entry.get("compliance_records", []),
    }


def list_tail_numbers(path: Path = DEFAULT_FLEET) -> list[str]:
    """Every tail in the registry. Used by the agent to recover from a typo."""
    try:
        registry = load_fleet(path)
    except (FileNotFoundError, json.JSONDecodeError):
        return []
    return [a.get("tail_number", "") for a in registry.get("aircraft", [])]
