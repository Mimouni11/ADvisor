"""Check the group rail against every aircraft and every group definition.

One wrong answer firing proves the check runs. It does not prove the check is
right, and this one has already been wrong twice: it missed a tail number
written with a typographic hyphen, and it read the registry's mods as text
instead of as the objects they are, which would have put a contradiction
warning on an aircraft that genuinely carries the mod.

So this asks the whole corpus instead of one example. For every aircraft in the
fleet and every group a directive defines by a mod or a service bulletin, it
works out from the registry whether that aircraft really is in that group, asks
the rail, and counts the disagreements.

    false positive   the aircraft carries the condition, the rail flags anyway
                     — a warning on a correct answer, the worst outcome
    false negative   the aircraft carries nothing, the rail stays quiet
                     — the failure this check exists to prevent

Both should be zero.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from advisor.rails.output_rail import (  # noqa: E402
    GROUP_DEFINITION, group_conditions, group_contradicted,
    registry_conditions)
from advisor.tools.fleet import load_fleet  # noqa: E402

CHUNKS = Path("indexes/dense/chunks.jsonl")


class _Call:
    def __init__(self, name, evidence):
        self.name, self.arguments, self.evidence = name, {}, evidence


class _Answer:
    def __init__(self, text, calls):
        self.text, self.tool_calls = text, calls
        self.citations, self.refused_by_rail = [], False


def definitions() -> list[tuple[str, str]]:
    """Every passage that defines groups, as (ad_number, text)."""
    found = []
    for line in CHUNKS.open(encoding="utf-8"):
        row = json.loads(line)
        text = row.get("text") or ""
        if GROUP_DEFINITION.search(text):
            found.append((row.get("ad_number") or "?", text))
    return found


def main() -> int:
    fleet = load_fleet()
    aircraft = fleet.get("aircraft", []) if isinstance(fleet, dict) else fleet
    passages = definitions()
    print(f"{len(aircraft)} aircraft x {len(passages)} group passages\n")

    checked = conditional = 0
    false_positive: list[str] = []
    false_negative: list[str] = []

    for plane in aircraft:
        tail = plane.get("tail_number") or "?"
        registry = json.dumps(plane, default=str)
        carries = registry_conditions(registry)

        for ad, passage in passages:
            groups = {m.group(1) for m in GROUP_DEFINITION.finditer(passage)}
            for group in sorted(groups):
                required = group_conditions(passage, group)
                checked += 1
                if not required:
                    continue            # defined by type or MSN; not checkable
                conditional += 1

                # The truth, from the registry: the aircraft is in this group
                # only if it carries one of the group's conditions.
                really_in = bool(required & carries)

                answer = _Answer(
                    f"{tail} is in Group {group} for AD {ad}.",
                    [_Call("search_directives", [{"text": passage}]),
                     _Call("get_aircraft", [{"text": registry}])])
                flagged = group_contradicted(answer)

                where = f"{tail} / AD {ad} / Group {group}"
                if really_in and flagged:
                    false_positive.append(
                        f"{where}: carries {sorted(required & carries)} "
                        f"and was flagged anyway")
                elif not really_in and not flagged:
                    false_negative.append(
                        f"{where}: needs one of {sorted(required)}, carries "
                        f"{sorted(carries) or 'nothing'}, not flagged")

    print(f"group claims examined        {checked}")
    print(f"  of those, condition-based  {conditional}  (the rest define a "
          f"group by type or MSN and are not checkable)")
    print(f"\nfalse positives (warning on a correct answer)  "
          f"{len(false_positive)}")
    for line in false_positive[:15]:
        print(f"    {line}")
    print(f"false negatives (wrong group not flagged)      "
          f"{len(false_negative)}")
    for line in false_negative[:15]:
        print(f"    {line}")

    ok = not false_positive and not false_negative
    print("\n" + ("PASS: the rail agrees with the registry on every "
                  "condition-based group." if ok else
                  "FAIL: see above."))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
