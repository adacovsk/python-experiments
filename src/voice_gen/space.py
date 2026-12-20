"""The take backend: Fish Audio Drama 3 in a private Hugging Face Space, on ZeroGPU.

The Space runs the game's `scripts/voice_studio_app.py` on top of Fish Audio's own
Drama 3 Space, and serves two endpoints: `/cast` invents a voice from a
description, `/clone` speaks a line in a reference clip's voice. Each returns the
WAV and the take's provenance (model revision, sampling, frames, finish reason).

GPU time comes out of the token's account's daily ZeroGPU allowance. When it runs
out the batch stops cleanly (`QuotaExhausted`) and resumes on the next run, as the
icon build does on Cloudflare's allowance. A Space that does not answer (asleep,
rebuilding, the network) stops it the same way (`SpaceUnavailable`): neither says
anything about the take, so neither may mark it refused.
"""

from __future__ import annotations

import re
from pathlib import Path


class QuotaExhausted(Exception):
    """The account's ZeroGPU allowance is spent for now. `retry_after` is the seconds
    ZeroGPU says it will take to come back, and `left` the seconds it says are left
    (negative once overdrawn); each is None when the message does not say.

    The refusal is the only place ZeroGPU reports what is left: Hugging Face offers no
    API for it, so the figure is exact but only as of the last refused call."""

    def __init__(self, message: str, retry_after: float | None = None, left: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after
        self.left = left


class SpaceUnavailable(Exception):
    """The Space could not be reached or did not answer in time. Nothing is wrong
    with the take: it is asked for again once the Space answers."""


class TakeFailed(Exception):
    """The Space refused or failed this one take; the batch goes on without it."""


# Fragments of the errors ZeroGPU raises when an account is out of GPU time.
QUOTA_MARKERS = ("quota", "GPU task aborted", "exceeded your")
# ZeroGPU's "Try again in 2:27:52" (or "in 4:05").
RETRY_AFTER = re.compile(r"try again in (?:(\d+):)?(\d+):(\d{2})", re.IGNORECASE)


# ZeroGPU's "(52s requested vs. -26s left)", or "(59s left vs. 60s requested)".
LEFT = re.compile(r"(-?\d+(?:\.\d+)?)s left", re.IGNORECASE)


def seconds_left(message: str) -> float | None:
    found = LEFT.search(message)
    return float(found.group(1)) if found else None


def retry_after(message: str) -> float | None:
    found = RETRY_AFTER.search(message)
    if not found:
        return None
    hours, minutes, seconds = (int(part or 0) for part in found.groups())
    return float(hours * 3600 + minutes * 60 + seconds)


def unreachable(error: BaseException) -> bool:
    """Whether `error`, or what it was raised from, is the transport failing rather
    than the Space answering. gradio_client lets httpx's errors through unwrapped,
    and a read timeout reads "The read operation timed out"."""
    import httpx

    while error is not None:
        if isinstance(error, (httpx.TransportError, TimeoutError, ConnectionError)):
            return True
        error = error.__cause__ or error.__context__
    return False


class Space:
    def __init__(self, space: str, token: str):
        if not space or not token:
            raise SystemExit("Set VOICE_GEN_SPACE (owner/name of the private Space) and log in with `hf auth login`.")
        from gradio_client import Client

        self.client = Client(space, token=token, verbose=False)

    def call(self, *args, api_name: str) -> tuple[bytes, dict]:
        try:
            audio, info = self.client.predict(*args, api_name=api_name)
        except Exception as error:  # gradio_client raises AppError, httpx errors, ...
            message = str(error)
            if any(marker.lower() in message.lower() for marker in QUOTA_MARKERS):
                raise QuotaExhausted(message, retry_after(message), seconds_left(message)) from error
            if unreachable(error):
                raise SpaceUnavailable(message or type(error).__name__) from error
            raise TakeFailed(message) from error
        path = Path(audio if isinstance(audio, str) else audio["path"])
        return path.read_bytes(), info

    def cast(self, description: str, transcript: str, temperature: float, top_p: float) -> tuple[bytes, dict]:
        return self.call(description, transcript, temperature, top_p, api_name="/cast")

    def clone(self, reference: Path, transcript: str, text: str, direction: str, temperature: float,
              top_p: float) -> tuple[bytes, dict]:
        from gradio_client import handle_file

        return self.call(handle_file(str(reference)), transcript, text, direction, temperature, top_p, api_name="/clone")
