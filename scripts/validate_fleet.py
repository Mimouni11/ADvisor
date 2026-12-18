#!/usr/bin/env python3
"""Validate the fleet registry against its JSON Schema and report what it covers.

Usage:
    python scripts/validate_fleet.py
    python scripts/validate_fleet.py --fleet data/fleet/example_aircraft.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from jsonschema import Draft202012Validator, FormatChecker


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--schema", type=Path, default=Path("data/fleet/schema.json"))
    ap.add_argument("--fleet", type=Path, default=Path("data/fleet/fleet.json"))
    args = ap.parse_args()

    schema = json.loads(args.schema.read_text(encoding="utf-8"))
    data = json.loads(args.fleet.read_text(encoding="utf-8"))

    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema, format_checker=FormatChecker())
    errors = sorted(validator.iter_errors(data), key=lambda e: list(e.path))

    if errors:
        print(f"{len(errors)} validation error(s):")
        for e in errors:
            where = "/".join(str(p) for p in e.path) or "(root)"
            print(f"  - {where}: {e.message}")
        return 1

    fleet = data["aircraft"]
    print(f"valid — {len(fleet)} aircraft, as_of {data['as_of']}\n")

    by_family: dict[str, int] = {}
    for a in fleet:
        by_family[a["type_family"]] = by_family.get(a["type_family"], 0) + 1
    print("by family:", ", ".join(f"{k} x{v}" for k, v in sorted(by_family.items())))
    models = sorted({a["model"] for a in fleet})
    print("models   :", ", ".join(models))

    print(f"\n{'tail':<8} {'model':<14} {'MSN':>6}  {'FH':>9} {'FC':>7}  mods  SBs  records")
    for a in sorted(fleet, key=lambda x: x["tail_number"]):
        c = a["counters"]
        print(f"{a['tail_number']:<8} {a['model']:<14} {a['msn']:>6}  "
              f"{c['flight_hours']:>9,.1f} {c['cycles']:>7,}  "
              f"{len(a.get('mods_embodied', [])):>4}  "
              f"{len(a.get('sbs_embodied', [])):>3}  "
              f"{len(a.get('compliance_records', [])):>7}")

    refs = sorted({r["ad_reference"]
                   for a in fleet for r in a.get("compliance_records", [])})
    print(f"\nADs referenced by compliance records: {', '.join(refs)}")
    mods = sorted({m["mod_number"] for a in fleet for m in a.get("mods_embodied", [])})
    print(f"Mods embodied across the fleet ....: {', '.join(mods) or 'none'}")
    sbs = sorted({s["sb_reference"] for a in fleet for s in a.get("sbs_embodied", [])})
    print(f"SBs embodied across the fleet .....: {', '.join(sbs) or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
