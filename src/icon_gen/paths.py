"""Where the game checkout and the working set of renders live.

All of it is set in pixi.toml's `[activation.env]`, so no machine's layout is written
into the code. The working set (raw pictures, queue, review marks) is kept out of the
game checkout: only approved icons reach the game, through `build.py --export`.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO = Path(os.environ["BEVY_RPG"])
OUTPUT = Path(os.environ["ICON_GEN_OUT"])
# Optional: without the reference checkout a monster's card shows its own facts only.
REFERENCE = Path(os.environ["RULES_REFERENCE"]) if os.environ.get("RULES_REFERENCE") else None
EDITOR = os.environ.get("ICON_GEN_EDITOR", "")


def data_dirs(repo: Path) -> list[Path]:
    """Every content pack's English data folder (`assets/packs/<pack>/data/en`), in pack
    order: the game's records are split across packs, so a reader walks all of them."""
    return sorted(repo.glob("assets/packs/*/data/en"))


def data_file(repo: Path, name: str) -> Path:
    """The one place that carries the data file `name`: a content pack (`npcs.json`) or
    the engine's own tables (`conditions.json`)."""
    found = [d / name for d in (*data_dirs(repo), repo / "assets/engine/data/en") if (d / name).exists()]
    if len(found) != 1:
        raise FileNotFoundError(f"{name}: expected exactly once under {repo}/assets/packs or assets/engine, found {len(found)}")
    return found[0]
