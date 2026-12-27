"""Explaining a provider that refused, to a person rather than a traceback.

Lifted out of ``scripts/ask.py`` when the browser interface needed it too. A
provider error reaches a user in both places, and two copies of this would
drift: the page would still be recommending a model name the CLI had stopped
suggesting.
"""

from __future__ import annotations


def explain_provider_error(error: Exception, settings) -> str:
    """A provider refusing the request is configuration, not a crash.

    A retired model name is the commonest case and arrives as a 404 buried in
    a sixty-line traceback. The name is a setting; say so.
    """
    text = str(error)
    if "NOT_FOUND" in text or "404" in text:
        hint = ""
        if "use models/" in text:
            hint = text.split("use models/", 1)[1].split()[0].rstrip(".,'\"")
            hint = f"\n  Google suggests: {hint}"
        return (f"The provider does not recognise model "
                f"{settings.model!r}.{hint}\n"
                f"  Model names are retired without warning. Set "
                f"ADVISOR_LLM_MODEL in .env to a current one.")
    if "API_KEY" in text or "PERMISSION_DENIED" in text or "401" in text:
        return ("The provider rejected the API key. Check GOOGLE_API_KEY "
                "in .env.")
    if "RESOURCE_EXHAUSTED" in text or "429" in text:
        return ("The provider is rate limiting. Wait, or switch to a local "
                "model with ADVISOR_LLM_PROVIDER=ollama.")
    if "DEADLINE_EXCEEDED" in text or "504" in text or "Timeout" in text:
        return ("The provider took too long and gave up. This is Google's own "
                "deadline, not the local timeout, and it is usually transient."
                "\n  Try again. If it keeps happening the conversation may be "
                "too large: lower ADVISOR_RESULTS so each search returns fewer "
                "passages.")
    if "503" in text or "UNAVAILABLE" in text or "500" in text:
        return ("The provider is unavailable. Transient — try again, or "
                "switch to ADVISOR_LLM_PROVIDER=ollama.")
    return f"{type(error).__name__}: {error}"
