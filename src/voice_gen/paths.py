"""Where the game checkout, the working set of takes and the Space live.

Set in pixi.toml's `[activation.env]` (paths), the environment (the Space) or
huggingface_hub's login (its token), so no machine's layout or account is written into the code. The
working set (candidate voices, takes, queue, review marks) is kept out of the game
checkout: only approved takes reach the game, through `build.py --export`, which
hands them to the game's own `voice-takes ingest`.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

REPO = Path(os.environ["BEVY_RPG"])
OUTPUT = Path(os.environ["VOICE_GEN_OUT"])
# The private Drama 3 Space serving the voice studio API (`owner/name`). Kept in the
# environment, like the Cloudflare credentials.
SPACE = os.environ.get("VOICE_GEN_SPACE", "")


def pixi() -> str:
    """The pixi executable, for running the game checkout's own tasks.

    Not just "pixi" from PATH: the systemd unit starts pixi by its full path from a
    login shell whose PATH need not hold it (the installer adds ~/.pixi/bin in
    ~/.bashrc, which a login `sh` does not read), and the gallery then failed to
    refresh its plan with "No such file or directory: 'pixi'". So: the pixi running
    us (`PIXI_EXE`, set by `pixi run`), else PATH, else where the installer puts it."""
    home = Path(os.environ.get("PIXI_HOME") or Path.home() / ".pixi")
    for candidate in (os.environ.get("PIXI_EXE"), shutil.which("pixi"), home / "bin" / "pixi"):
        if candidate and os.access(candidate, os.X_OK) and Path(candidate).is_file():
            return str(candidate)
    raise SystemExit("pixi not found: not in PIXI_EXE, on PATH or in ~/.pixi/bin. "
                     "Run voice_gen through `pixi run`, or put pixi on PATH.")


def token() -> str:
    """A Hugging Face token that can read the Space; GPU time is charged to its account.
    `HF_TOKEN` if set, else the login `hf auth login` stored. Asked for at each
    connection rather than once, because a browser login's token expires and
    huggingface_hub refreshes it when it is read."""
    from huggingface_hub import get_token

    return get_token() or ""  # reads HF_TOKEN first
