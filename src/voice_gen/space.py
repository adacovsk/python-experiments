"""The take backend: Fish Audio Drama 3 in a private Hugging Face Space, on ZeroGPU.

The Space runs the game's `scripts/voice_studio_app.py` on top of Fish Audio's own
Drama 3 Space, and serves two endpoints: `/cast` invents a voice from a
description, `/clone` speaks a line in a reference clip's voice. Each returns the
WAV and the take's provenance (model revision, sampling, frames, finish reason).

GPU time comes out of the token's account's daily ZeroGPU allowance. When it runs
out the batch stops cleanly (`QuotaExhausted`) and resumes on the next run, as the
icon build does on Cloudflare's allowance.
"""

from __future__ import annotations

from pathlib import Path


class QuotaExhausted(Exception):
    """The account's ZeroGPU allowance is spent for now."""


class TakeFailed(Exception):
    """The Space refused or failed this one take; the batch goes on without it."""


# Fragments of the errors ZeroGPU raises when an account is out of GPU time.
QUOTA_MARKERS = ("quota", "GPU task aborted", "exceeded your")


class Space:
    def __init__(self, space: str, token: str):
        if not space or not token:
            raise SystemExit("Set VOICE_GEN_SPACE (owner/name of the private Space) and log in with `hf auth login`.")
        from gradio_client import Client

        self.client = Client(space, hf_token=token, verbose=False)

    def call(self, *args, api_name: str) -> tuple[bytes, dict]:
        try:
            audio, info = self.client.predict(*args, api_name=api_name)
        except Exception as error:  # gradio_client raises AppError, httpx errors, ...
            message = str(error)
            if any(marker.lower() in message.lower() for marker in QUOTA_MARKERS):
                raise QuotaExhausted(message) from error
            raise TakeFailed(message) from error
        path = Path(audio if isinstance(audio, str) else audio["path"])
        return path.read_bytes(), info

    def cast(self, description: str, transcript: str, temperature: float, top_p: float) -> tuple[bytes, dict]:
        return self.call(description, transcript, temperature, top_p, api_name="/cast")

    def clone(self, reference: Path, transcript: str, text: str, direction: str, temperature: float,
              top_p: float) -> tuple[bytes, dict]:
        from gradio_client import handle_file

        return self.call(handle_file(str(reference)), transcript, text, direction, temperature, top_p, api_name="/clone")
