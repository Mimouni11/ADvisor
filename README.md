# ADvisor

An agent that tells a maintenance engineer whether an Airworthiness Directive (AD) applies
to a given aircraft, what it requires, and by when it must be done. Covers the ATR 72 and
the A320 family.

See [docs/BACKLOG.md](docs/BACKLOG.md) for the plan and current status.

## Data

Airworthiness Directives are real, downloaded from the public
[EASA Safety Publications Tool](https://ad.easa.europa.eu/).

**Everything else is synthetic.** The fleet registry (`data/fleet/`) and the maintenance
policy (`data/policy/`) were invented for this project. Registrations, serial numbers,
flight hours, component serials and compliance records are made up, and any resemblance to
a real aircraft or a real operator's records is incidental. Nothing here may be used for
actual airworthiness decisions.

## Setup

```bash
uv sync --group dev          # add --group ui for the browser interface
```
