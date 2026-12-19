"""Where the game checkout, the working set of takes and the Space live.

Set in pixi.toml's `[activation.env]` (paths) or the environment (the Space and
its token), so no machine's layout or account is written into the code. The
working set (candidate voices, takes, queue, review marks) is kept out of the game
checkout: only approved takes reach the game, through `build.py --export`, which
hands them to the game's own `voice-takes ingest`.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO = Path(os.environ["BEVY_RPG"])
OUTPUT = Path(os.environ["VOICE_GEN_OUT"])
# The private Drama 3 Space serving the voice studio API (`owner/name`), and a
# Hugging Face token that can read it. Kept in the environment, like the Cloudflare
# credentials: GPU time is charged to the token's account.
SPACE = os.environ.get("VOICE_GEN_SPACE", "")
TOKEN = os.environ.get("HF_TOKEN", "")
