"""Serve the browser interface.

    python scripts/chat_ui.py

Asks Gemini by default: a local turn costs 40-60 seconds, which in a browser
reads as broken rather than as slow. ADVISOR_UI_PROVIDER=ollama to use the
local model anyway, with the latency that implies.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from advisor.ui.app import build  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true",
                    help="a public Gradio link, for showing someone remotely")
    args = ap.parse_args()

    try:
        import gradio  # noqa: F401, PLC0415
    except ImportError:
        print("gradio is not installed:\n\n"
              "  uv sync --group dev --group ui\n", file=sys.stderr)
        return 2

    from advisor.ui.app import CSS  # noqa: PLC0415

    # Gradio 6 takes the theme and the stylesheet at launch, not on Blocks.
    build().queue().launch(server_port=args.port, share=args.share,
                           inbrowser=True, css=CSS,
                           theme=gradio.themes.Soft())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
