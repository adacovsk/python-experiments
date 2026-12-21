"""What the game needs recorded, as the game's own `voice-takes plan` describes it.

Which NPC speaks which line, in which voice, is resolved by the game's scripts
(`scripts/voice_roles.py`); re-deriving it here would drift. So the plan is
asked for: `pixi run voice-takes plan` in the checkout writes a zip whose layout
is fixed by the game's `scripts/voice_studio_core.py`, and its `format` is
checked rather than trusted.
"""

from __future__ import annotations

import json
import subprocess
import zipfile
from dataclasses import dataclass
from pathlib import Path

from paths import pixi

# The game's plan / export layout version (`voice_studio_core.FORMAT`).
FORMAT = 1
MODEL_REPO = "fishaudio/drama-3"
GENERIC = "generic"
SCOPES = (GENERIC, "campaign")


@dataclass(frozen=True)
class Clip:
    voice: str
    line_id: str
    text: str
    text_sha256: str
    # missing / stale / current, as the game's ledger sees it.
    status: str
    roles: tuple[str, ...]
    # "generic" (any world plays it) or "campaign" (one authored campaign does).
    scope: str

    @property
    def key(self) -> str:
        return f"{self.voice}/{self.line_id}"

    @property
    def order(self) -> tuple[bool, str]:
        """Generic lines first: every playthrough hears them, a campaign line only its campaign."""
        return (self.scope != GENERIC, self.key)


@dataclass
class Plan:
    model: dict
    # voice ("<profile>.<ancestry>.<sex>") ->
    # {"profile", "ancestry", "sex", "casting_description", "reference": ledger record | None}
    voices: dict[str, dict]
    clips: dict[str, Clip]
    # voice -> the FLAC the game clones that voice from, for voices already cast.
    references: dict[str, bytes]


def refresh(repo: Path, destination: Path) -> Plan:
    """Ask the checkout for a fresh plan, then read it."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        [pixi(), "run", "--manifest-path", str(repo / "pixi.toml"), "voice-takes", "plan", str(destination)],
        cwd=repo, capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise SystemExit(f"{repo} could not write a voice plan (is it a checkout with `voice-takes`?):\n"
                         f"{result.stderr.strip()}")
    return read(destination)


def read(path: Path) -> Plan:
    with zipfile.ZipFile(path) as archive:
        document = json.loads(archive.read("plan.json"))
        if document.get("format") != FORMAT:
            raise ValueError(f"{path}: plan format {document.get('format')!r}, this voice_gen reads {FORMAT}")
        references = {Path(n).stem: archive.read(n) for n in archive.namelist()
                      if n.startswith("references/") and n.endswith(".flac")}
    clips = [Clip(c["voice_key"], c["line_id"], c["text"], c["text_sha256"], c["status"], tuple(c["roles"]), c["scope"])
             for c in document["clips"]]
    return Plan(document["model"], document["voices"], {c.key: c for c in clips}, references)
