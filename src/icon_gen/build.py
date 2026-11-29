"""Render and compose an icon for every ability in a bevy-rpg checkout.

    pixi run icons --sample 20                 # a spread across ability types, for review
    pixi run icons --only fireball,heal        # specific ability keys
    pixi run icons --all                       # every ability (resumable; run overnight)
    pixi run icons --report                    # coverage only, renders nothing
    pixi run icons --reroll hermit,frostbite   # throw away these pictures and paint new ones
    pixi run icons --all --model flux --reverse   # local FLUX from the back while Cloudflare takes the front
    pixi run icons --backend cloudflare --watch   # regenerate whatever gets flagged in the live gallery

For each ability:
1. **Picture** — the AI paints one concrete subject in full colour on a plain black
   background, from the ability's line in concepts.json (falling back to the record's
   own name and description). Cached: re-rendered only when its prompt or seed
   changes, so an interrupted `--all` picks up where it stopped.
2. **Compose** — frame, picture, colour coding and badges from the record's data
   (compose.py).
3. **Uniqueness** — any two finished icons too alike to tell apart get the later key's
   picture re-rolled with a new seed, up to `--max-rerolls` times.
4. **Coverage** — every ability key has an icon and a concept, and nothing is left for
   a deleted key.

Outputs land in $ICON_GEN_OUT/<set>/ (default `main`, shared by both backends): `glyphs/` (raw pictures),
`icons/<size>/` (finished icons, named by ability key), `manifest.json`, `sheet.png`
(this run's batch), and `gallery.html` (every icon, labelled, click to build a
`--reroll` command).
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import shutil
import sys
import time
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

import abilities as ability_data
import gallery
import portraits
import prompts
from compose import PALETTE, compose, compose_portrait
from paths import OUTPUT, REPO
from render import MODELS, CloudflareRenderer, PromptRefused, QuotaExhausted, Renderer
from unique import collisions, fingerprint

HERE = Path(__file__).resolve().parent

# Art direction, one per ability key: a single concrete image drawn from the record's
# name, description and traits. Kept here rather than in the game's records because the
# engine never reads it.
# Conditions state their side in palette.toml; they have no mechanics to read it from.
PALETTE_SIDES: dict[str, list[str]] = PALETTE.get("condition_side", {})
CONCEPT_FILES = {"abilities": "concepts.json", "conditions": "concepts_conditions.json", "effects": "concepts_effects.json",
                 "items": "concepts_items.json",
                 "players": portraits.CONCEPT_FILE.name, "npcs": portraits.CONCEPT_FILE.name,
                 "monsters": portraits.MONSTER_CONCEPT_FILE.name}
# Record sets that are portraits rather than icons: assembled subjects, their own style,
# composed without palette or badges, at a larger size.
PORTRAITS = ("players", "npcs", "monsters")


def default_size(records: str) -> int:
    """128 keeps an icon sharp to 250% UI scale; a portrait is shown larger."""
    return 256 if records in PORTRAITS else 128
# Pictures meant to read as steps of one image (seen, hidden, undetected...): each
# list in concepts_series.json, `{records: {series: [keys]}}`, is painted from one
# seed, so its near-identical concept lines come out as the same composition.
SERIES_FILE = HERE / "concepts_series.json"
# A portrait whose outer ring is mostly this bright was painted on paper or inside a
# drawn mat, usually with a caption, instead of on the black backdrop; it is painted
# again, this many times at most, and the darkest-edged try is kept.
FRAMED_LEVEL, FRAMED_SHARE, FRAMED_RETRIES = 60, 0.5, 2


def default_set(records: str) -> str:
    return "main" if records == "abilities" else records


def framed(png: bytes) -> float:
    """The share of the picture's outer ring that is not backdrop-dark."""
    with Image.open(io.BytesIO(png)) as image:
        grey = np.asarray(image.convert("L"))
    edge = max(1, grey.shape[1] // 25)
    ring = np.concatenate([grey[:edge].ravel(), grey[-edge:].ravel(),
                           grey[edge:-edge, :edge].ravel(), grey[edge:-edge, -edge:].ravel()])
    return float((ring > FRAMED_LEVEL).mean())


# One model per process however many sets it serves: loading FLUX twice would not fit.
RENDERERS: dict[tuple[str, str], Renderer | CloudflareRenderer] = {}


def load_records(kind: str, repo: Path) -> dict[str, ability_data.Ability]:
    """The records one set renders: abilities, conditions, buff/debuff effects, items, or portraits."""
    if kind == "abilities":
        return ability_data.load(repo)
    if kind == "items":
        return ability_data.load_items(repo, ability_data.load(repo))
    if kind == "players":
        return portraits.load_players(repo)
    if kind == "npcs":
        return portraits.load_npcs(repo)
    if kind == "monsters":
        return portraits.load_monsters(repo)
    conditions = ability_data.load_conditions(repo, PALETTE_SIDES)
    if kind == "conditions":
        return conditions
    return ability_data.load_effects(repo, set(conditions))


def seed_for(key: str, attempt: int) -> int:
    """Stable per key, so a re-run reproduces the same icon; a re-roll bumps it."""
    return zlib.crc32(key.encode()) % 1_000_000 + attempt * 1_000_003


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # exists, owned by someone else
    return True


def write_atomically(path: Path, data: bytes) -> None:
    """Readers (the gallery, the other build) see the old file or the new one, never half."""
    temporary = path.with_suffix(f".{os.getpid()}.part")
    temporary.write_bytes(data)
    os.replace(temporary, path)


class Queue:
    """Icons flagged in the live gallery: one file per key in `<set>/queue/`. A build
    claims a flag by renaming it to `<key>.<pid>` — atomic, so when two builds fill the
    set at once exactly one handles it — and deletes it once the new picture is in,
    which is what clears the flag on the page.

    An empty flag asks for a new picture. One holding JSON asks for something gentler:
    `{"improve": "<instruction>"}` edits the current picture, `{"undo": true}` puts back
    the picture from before the last edit, `{"revert": true}` the original, and
    `{"previous": true}` the picture a repaint replaced."""

    def __init__(self, directory: Path):
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)

    def flagged(self) -> list[str]:
        self.recover()
        return sorted(p.name for p in self.directory.iterdir() if "." not in p.name)

    def recover(self) -> None:
        """Release claims whose process is gone (killed, crashed, rebooted), so their
        flags go back in the queue instead of reading "regenerating" forever."""
        for claimed in self.directory.glob("*.*"):
            key, _, pid = claimed.name.rpartition(".")
            if not pid.isdigit() or alive(int(pid)):
                continue
            try:
                os.rename(claimed, self.directory / key)
            except FileNotFoundError:
                pass  # another build recovered it first

    def claim(self, key: str) -> Path | None:
        claimed = self.directory / f"{key}.{os.getpid()}"
        try:
            os.rename(self.directory / key, claimed)
        except FileNotFoundError:
            return None  # un-flagged, or the other build got there first
        return claimed

    def release(self, claimed: Path, key: str) -> None:
        """Put a claim back unfinished (allowance ran out), so the flag stays up."""
        os.rename(claimed, self.directory / key)

    @staticmethod
    def request(flag: Path) -> dict:
        """What a flag asks for: {} for a new picture, else its JSON."""
        try:
            text = flag.read_text().strip()
        except FileNotFoundError:
            return {}
        return json.loads(text) if text else {}


class Build:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        # One set per --set name, shared by every backend: the prompts are identical, so a
        # picture from either is interchangeable, and both can fill the same set at once.
        self.out = args.out / args.set
        self.glyphs = self.out / "glyphs"
        self.history = self.glyphs / "history"
        self.icons = self.out / "icons" / str(args.icon_size)
        self.history.mkdir(parents=True, exist_ok=True)
        self.icons.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.out / "manifest.json"
        self.manifest: dict[str, dict] = json.loads(self.manifest_path.read_text()) if self.manifest_path.exists() else {}
        self.refused: list[str] = []
        self.bumped: dict[str, int] = {}  # re-rolled keys -> the attempt to render next
        self.queue = Queue(self.out / "queue")
        self.pictures: dict[str, str] = {}  # record key -> shared picture key, where one is shared
        self.portrait = args.records in PORTRAITS
        self.concept_file = HERE / CONCEPT_FILES[args.records]
        self.concepts_seen = self.concept_stamp()
        # An icon set's concept lines, one per picture. A portrait's are per part and
        # already folded into its record's subject.
        self.concepts: dict[str, str] = {} if self.portrait else self.read_concepts()

    def read_concepts(self) -> dict[str, str]:
        return json.loads(self.concept_file.read_text()) if self.concept_file.exists() else {}

    def series(self) -> dict[str, list[str]]:
        """This set's series, read fresh: they are edited while builds run."""
        return json.loads(SERIES_FILE.read_text()).get(self.args.records, {}) if SERIES_FILE.exists() else {}

    def series_of(self, picture: str) -> str | None:
        return next((name for name, keys in self.series().items() if picture in keys), None)

    def concept_stamp(self) -> int:
        return self.concept_file.stat().st_mtime_ns if self.concept_file.exists() else 0

    def refresh(self, every: dict[str, ability_data.Ability]) -> None:
        """Pick up concept lines edited in the gallery since this build started: a
        `--watch` build runs for days, and would otherwise repaint an edited icon
        from the line it was trying to replace."""
        stamp = self.concept_stamp()
        if stamp == self.concepts_seen:
            return
        self.concepts_seen = stamp
        if self.portrait:
            # A portrait's concepts are folded into its record's subject at load.
            every.clear()
            every.update(load_records(self.args.records, self.args.repo))
        else:
            self.concepts = self.read_concepts()

    def renderer(self) -> Renderer | CloudflareRenderer:
        # Started on first use: a run with every picture cached never loads the model.
        which = (self.args.backend, self.args.model)
        if which not in RENDERERS:
            if self.args.backend == "cloudflare":
                RENDERERS[which] = CloudflareRenderer().__enter__()
            else:
                print(f"Loading {self.args.model} ...", flush=True)
                RENDERERS[which] = Renderer(self.args.model).__enter__()
        return RENDERERS[which]

    @staticmethod
    def close() -> None:
        for renderer in RENDERERS.values():
            renderer.__exit__()
        RENDERERS.clear()

    def glyph(self, ability: ability_data.Ability) -> bytes:
        # Read fresh: the other build filling this set may have painted it since we
        # started. A re-rolled key's bumped attempt is applied on top.
        if self.manifest_path.exists():
            self.manifest = json.loads(self.manifest_path.read_text())
        picture = ability.picture or ability.key
        entry = self.manifest.get(picture, {})
        # A series is painted from one seed and re-rolled as a whole, so its attempt is
        # the series' own, kept in the manifest beside the pictures'.
        series = self.series_of(picture)
        shared = f"series:{series}"
        attempt = (self.manifest.get(shared, {}).get("attempt", 0) if series
                   else self.bumped.get(picture, entry.get("attempt", 0)))
        prompt = prompts.prompt(ability, self.concepts, self.args.records, self.portrait)
        seed = seed_for(shared if series else picture, attempt)
        path = self.glyphs / f"{picture}.png"
        # An edited or restored picture was chosen by someone looking at it, so a changed
        # concept or style does not repaint it — only a re-roll (a new seed) does. Otherwise
        # an `--all` pass after a concept edit silently swaps out pictures already fixed up.
        kept = entry.get("edits") or entry.get("restored")
        if path.exists() and entry.get("seed") == seed and (kept or entry.get("prompt") == prompt):
            return path.read_bytes()
        png = self.renderer().render(prompt, prompts.NEGATIVE, seed)
        if self.portrait:
            share = framed(png)
            for _ in range(FRAMED_RETRIES):
                if share <= FRAMED_SHARE:
                    break
                try:
                    again = self.renderer().render(prompt, prompts.NEGATIVE, seed_for(picture, attempt + 1))
                except QuotaExhausted:
                    break  # keep the try in hand; the next picture reports the allowance
                attempt += 1
                print(f"  {picture}: painted inside a frame or on paper, trying again", flush=True)
                if framed(again) < share:
                    png, share, seed = again, framed(again), seed_for(picture, attempt)
            # The kept try's own attempt, so the cache finds the seed it was painted from.
            attempt = next(n for n in range(attempt + 1) if seed_for(picture, n) == seed)
            if picture in self.bumped:
                self.bumped[picture] = attempt
        if path.exists():
            self.set_aside(picture, entry)
        write_atomically(path, png)
        self.record(picture, {"prompt": prompt, "seed": seed, "attempt": attempt})
        return png

    def set_aside(self, picture: str, entry: dict) -> None:
        """Move the current picture — with its manifest entry and, if edited, its whole
        chain of steps — to `history/replaced/<picture>@<ns>/` rather than overwrite it,
        so the gallery's "Previous picture" can put it back."""
        dest = self.history / "replaced" / f"{picture}@{time.time_ns()}"
        dest.mkdir(parents=True)
        for step in self.history.glob(f"{picture}.*"):
            os.replace(step, dest / step.name)
        os.replace(self.glyphs / f"{picture}.png", dest / f"{picture}.png")
        (dest / "entry.json").write_text(json.dumps(entry, indent=1, sort_keys=True) + "\n")

    def previous(self, key: str, every: dict[str, ability_data.Ability]) -> bool:
        """Swap in the picture most recently replaced, edits and all; the current one is
        set aside in its place, so asking again swaps back. False when there is none."""
        picture = every[key].picture or key
        versions = gallery.replaced_versions(self.history).get(picture)
        if not versions:
            return False
        source = self.history / "replaced" / f"{picture}@{max(versions)}"
        entry = json.loads(self.manifest_path.read_text()).get(picture, {}) if self.manifest_path.exists() else {}
        if (self.glyphs / f"{picture}.png").exists():
            self.set_aside(picture, entry)
        for step in source.glob(f"{picture}.*"):
            os.replace(step, (self.glyphs if step.suffix == ".png" else self.history) / step.name)
        restored = json.loads((source / "entry.json").read_text())
        (source / "entry.json").unlink()
        source.rmdir()
        self.record(picture, {**restored, "restored": True})
        for user in self.users(picture, every):
            self.make(every[user], force=True)
        return True

    def restore(self, picture: str, step: int, entry: dict, every: dict[str, ability_data.Ability]) -> None:
        """Put back the picture from before edit `step` (0 is the original) and recompose."""
        write_atomically(self.glyphs / f"{picture}.png", (self.history / f"{picture}.{step}").read_bytes())
        self.record(picture, {**entry, "edits": entry["edits"][:step]})
        for user in self.users(picture, every):
            self.make(every[user], force=True)

    def users(self, picture: str, every: dict[str, ability_data.Ability]) -> list[str]:
        """Every record drawn from this picture: one, or both sides of a shared effect."""
        return [key for key, record in every.items() if (record.picture or key) == picture]

    def improve(self, key: str, instruction: str, every: dict[str, ability_data.Ability]) -> None:
        """Edit the current picture as `instruction` says, instead of painting a new one.

        The picture keeps its manifest prompt and seed, so the cache goes on serving the
        edited one; the instructions are listed under `edits`, and the picture each one
        replaced is kept as `glyphs/history/<picture>.<step>` — `.0` the original — for
        `undo` and `revert`. A later re-roll paints from scratch; the chain is then moved
        to `history/replaced/`, where "Previous picture" can bring it back."""
        record = every[key]
        picture = record.picture or key
        # Through the cache first: a picture never painted is painted before it is edited.
        # A concept changed since does not repaint it — the edit is of the picture on screen.
        base = self.glyph(record)
        entry = self.manifest[picture]
        edits = entry.get("edits", [])
        with Image.open(io.BytesIO(base)) as image:
            size = min(1024, max(256, image.width))
        renderer = self.renderer()
        edited = renderer.edit(base, instruction, seed_for(picture, entry.get("attempt", 0)) + len(edits) + 1, size)
        write_atomically(self.history / f"{picture}.{len(edits)}", base)
        write_atomically(self.glyphs / f"{picture}.png", edited)
        self.record(picture, {**entry, "edits": [*edits, instruction]})
        for user in self.users(picture, every):
            self.make(every[user], force=True)

    def by_hand(self, key: str, edited: bytes, every: dict[str, ability_data.Ability]) -> None:
        """Take a picture edited in an image editor as the next step of its edit chain,
        so it is kept through later passes and undone like any other edit. Needs no
        model, so the gallery does this itself rather than queueing it for a build."""
        picture = every[key].picture or key
        path = self.glyphs / f"{picture}.png"
        entry = json.loads(self.manifest_path.read_text()).get(picture, {}) if self.manifest_path.exists() else {}
        edits = entry.get("edits", [])
        write_atomically(self.history / f"{picture}.{len(edits)}", path.read_bytes())
        write_atomically(path, edited)
        self.record(picture, {**entry, "edits": [*edits, "edited by hand"]})
        for user in self.users(picture, every):
            self.make(every[user], force=True)

    def undo(self, key: str, every: dict[str, ability_data.Ability], to_original: bool = False) -> bool:
        """Put back the picture from before the last edit, or the original; False when the
        picture has no edits. The step files stay: the next edit overwrites them in turn."""
        picture = every[key].picture or key
        entry = json.loads(self.manifest_path.read_text()).get(picture, {}) if self.manifest_path.exists() else {}
        edits = entry.get("edits", [])
        step = 0 if to_original else len(edits) - 1
        if not edits or not (self.history / f"{picture}.{step}").exists():
            return False
        self.restore(picture, step, entry, every)
        return True

    def record(self, key: str, entry: dict) -> None:
        """Save one key's manifest entry without losing anyone else's.

        Two builds can fill a set at once (Cloudflare from the front, local from the
        back), so the file is re-read and merged rather than overwritten from this
        process's copy, and replaced atomically so a reader never sees half of it.
        """
        on_disk = json.loads(self.manifest_path.read_text()) if self.manifest_path.exists() else {}
        on_disk[key] = entry
        self.manifest = {**on_disk, **{key: entry}}
        temporary = self.manifest_path.with_suffix(f".{os.getpid()}.tmp")
        temporary.write_text(json.dumps(on_disk, indent=1, sort_keys=True))
        os.replace(temporary, self.manifest_path)

    def drain(self, every: dict[str, ability_data.Ability], limit: int | None = None) -> int:
        """Handle the icons flagged in the gallery, ahead of the run's own list: all of
        them, or at most `limit` so a watching build can take turns between sets."""
        self.refresh(every)
        done = 0
        for key in self.queue.flagged():
            if limit is not None and done >= limit:
                break
            # Only Workers AI edits; the local server has no edit model loaded. Leaving the
            # flag unclaimed keeps it for the Cloudflare build rather than failing it here.
            if "improve" in Queue.request(self.queue.directory / key) and self.args.backend != "cloudflare":
                continue
            if key not in every or (claimed := self.queue.claim(key)) is None:
                continue
            request = Queue.request(claimed)
            try:
                if "improve" in request:
                    self.improve(key, str(request["improve"]), every)
                    outcome = f"improved: {request['improve']}"
                elif request.get("previous"):
                    outcome = "previous picture restored" if self.previous(key, every) else "no previous picture"
                elif request.get("undo") or request.get("revert"):
                    reverted = bool(request.get("revert"))
                    done_what = "reverted to the original" if reverted else "last improvement undone"
                    outcome = done_what if self.undo(key, every, reverted) else "no improvements to undo"
                else:
                    rest = self.reroll(key)
                    outcome = "regenerated" if self.make(every[key]) else "refused by the content filter"
                    for member in rest:
                        if member in every:
                            self.make(every[member])
            except QuotaExhausted:
                self.queue.release(claimed, key)
                raise
            except PromptRefused:
                self.refused.append(key)
                outcome = "edit refused by the content filter"
            claimed.unlink(missing_ok=True)
            if "refused" in outcome:
                # Left beside the queue so the gallery says so: without it a refused flag
                # simply vanished, and the unchanged picture read as a repaint that came
                # out the same. Flagging again or un-flagging clears it (serve.flag).
                (self.queue.directory / f"{key}.refused").touch()
            done += 1
            print(f"  {key} (flagged in the gallery): {outcome}", flush=True)
        return done

    def approved(self, key: str) -> bool:
        """Approved in the gallery and not replaced since: the mark is the icon's mtime."""
        path = self.icons / f"{key}.png"
        mark = gallery.reviewed_marks(self.icons).get(key)
        return mark is not None and path.exists() and int(path.stat().st_mtime) == mark

    def make(self, ability: ability_data.Ability, force: bool = False) -> Path | None:
        # An approved icon is final: a later style or prompt change must not repaint it and
        # send it back to review. Only an explicit re-roll or gallery flag replaces it.
        if not force and ability.key not in self.bumped and self.approved(ability.key):
            return self.icons / f"{ability.key}.png"
        try:
            picture = self.glyph(ability)
        except PromptRefused:
            self.refused.append(ability.key)
            return None
        icon = (compose_portrait(picture, self.args.icon_size) if self.portrait
                else compose(ability, picture, self.args.icon_size))
        path = self.icons / f"{ability.key}.png"
        encoded = io.BytesIO()
        icon.save(encoded, format="PNG")
        # Leave an unchanged icon untouched: an approval is the icon's mtime, and an `--all`
        # pass re-composes every cached picture, so rewriting identical bytes un-approved them.
        if not path.exists() or path.read_bytes() != encoded.getvalue():
            write_atomically(path, encoded.getvalue())
        return path

    def reroll(self, key: str) -> list[str]:
        """Ask for a new picture, and name the other records that must be made again
        with it: the rest of a series, which is one composition and re-rolls whole."""
        # Re-rolling one direction of an effect repaints the picture both share.
        key = self.pictures.get(key, key)
        series = self.series_of(key)
        if series:
            shared = f"series:{series}"
            on_disk = json.loads(self.manifest_path.read_text()) if self.manifest_path.exists() else {}
            attempt = on_disk.get(shared, {}).get("attempt", 0) + 1
            self.record(shared, {"attempt": attempt})
            members = self.series()[series]
            # Marked re-rolled, so an approved member is repainted with the rest.
            self.bumped.update(dict.fromkeys(members, attempt))
            return [member for member in members if member != key]
        current = self.bumped.get(key, self.manifest.get(key, {}).get("attempt", 0))
        self.bumped[key] = current + 1
        return []


def sheet(paths: list[Path], dest: Path, cell: int) -> None:
    cols = math.ceil(math.sqrt(len(paths)))
    rows = math.ceil(len(paths) / cols)
    gap = max(4, cell // 16)
    image = Image.new("RGBA", (cols * (cell + gap) + gap, rows * (cell + gap) + gap), (40, 40, 46, 255))
    for i, path in enumerate(paths):
        with Image.open(path) as icon:
            image.alpha_composite(icon.convert("RGBA").resize((cell, cell), Image.Resampling.LANCZOS),
                                  (gap + (i % cols) * (cell + gap), gap + (i // cols) * (cell + gap)))
    image.save(dest)


def sample(all_abilities: dict[str, ability_data.Ability], count: int) -> list[str]:
    """A deterministic spread: round-robin over ability types."""
    by_kind: dict[str, list[str]] = {}
    for key in sorted(all_abilities):
        by_kind.setdefault(all_abilities[key].kind, []).append(key)
    picked: list[str] = []
    while len(picked) < count and any(by_kind.values()):
        for kind in sorted(by_kind):
            if by_kind[kind] and len(picked) < count:
                # Spread within a kind too, instead of its alphabetically first keys.
                keys = by_kind[kind]
                picked.append(keys.pop(zlib.crc32(kind.encode() + bytes([len(picked)])) % len(keys)))
    return picked


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", type=Path, default=REPO)
    parser.add_argument("--model", choices=tuple(MODELS), default="klein", help="local backend's model")
    parser.add_argument("--records", choices=tuple(CONCEPT_FILES), default="abilities",
                        help="what to make icons for: abilities, conditions, buff/debuff effects, items, "
                             "or player / NPC / monster portraits")
    parser.add_argument("--set", help="output set (default: main for abilities, else the records name)")
    parser.add_argument("--reverse", action="store_true",
                        help="work from the end of the list, so a second build can fill the set from the other side")
    parser.add_argument("--backend", choices=("local", "cloudflare"), default="local",
                        help="cloudflare: FLUX.2 klein 4B on Workers AI (seconds per image, daily free allowance)")
    parser.add_argument("--icon-size", type=int, help="export size (default 128 for icons, 256 for portraits)")
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--only", help="comma-separated ability keys")
    which.add_argument("--sample", type=int, help="this many abilities spread across types")
    which.add_argument("--all", action="store_true")
    which.add_argument("--report", action="store_true", help="coverage and collisions only")
    which.add_argument("--reroll", help="comma-separated ability keys whose pictures to replace (bad hands, wrong subject)")
    parser.add_argument("--watch", action="store_true",
                        help="after the list (or with no list), keep regenerating icons flagged in the live gallery until stopped")
    # Report-only by default: on dark engraved icons the shape hash matches pictures a
    # person tells apart at a glance, and every automatic re-roll spends allowance.
    parser.add_argument("--max-rerolls", type=int, default=0,
                        help="automatic re-rolls of look-alike icons (default 0: just list them)")
    parser.add_argument("--max-bits", type=int, default=40, help="shape distance (of 256) at or below which icons collide")
    parser.add_argument("--max-colour", type=float, default=40.0, help="colour distance at or below which icons collide")
    parser.add_argument("--export", type=Path, help="copy approved icons here, e.g. a bevy-rpg assets dir")
    parser.add_argument("--export-size", type=int, help="size to export at, when the game wants a smaller one (ability icons: 64)")
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if not (args.only or args.sample or args.all or args.report or args.reroll or args.watch):
        parser.error("choose what to render: --only, --sample, --all, --reroll, --report or --watch")

    args.icon_size = args.icon_size or default_size(args.records)
    own_set = args.set is None
    args.set = args.set or default_set(args.records)
    every = load_records(args.records, args.repo)
    if not every:
        sys.exit(f"no {args.records} records under {args.repo}/assets/packs/*/data/en")
    if args.only or args.reroll:
        targets = (args.only or args.reroll).split(",")
        unknown = [key for key in targets if key not in every]
        if unknown:
            sys.exit(f"not ability keys in {args.repo}: {', '.join(unknown)}")
    elif args.sample:
        targets = sample(every, args.sample)
    elif args.all:
        targets = sorted(every)
    else:
        targets = []
    if args.reverse:
        targets = targets[::-1]

    build = Build(args)
    build.pictures = {key: record.picture for key, record in every.items() if record.picture}
    # A watching build serves the gallery's flags for every set, not only its own: a
    # flag is someone waiting, whichever set this build happens to be filling.
    watched = [(build, every)]
    for kind in CONCEPT_FILES if args.watch and own_set else ():
        if kind != args.records:
            other = Build(argparse.Namespace(**{**vars(args), "records": kind, "set": default_set(kind),
                                                "icon_size": default_size(kind)}))
            records = load_records(kind, args.repo)
            other.pictures = {key: record.picture for key, record in records.items() if record.picture}
            watched.append((other, records))

    def drain() -> int:
        # One flag per set per round: draining a set whole before the next let a long
        # queue in one set (dozens of portraits at an hour each on the local model) hold
        # every other set's flags for days.
        total = 0
        while handled := sum(each.drain(records, limit=1) for each, records in watched):
            total += handled
        return total
    if args.reroll:
        # A new attempt number changes the cache key, so the next render replaces it;
        # the old picture is set aside under history/replaced/, not overwritten.
        for key in targets:
            build.reroll(key)
    clashes: list[tuple[str, str, int, float]] = []
    try:
        try:
            done = 0
            for done, key in enumerate(targets, start=1):
                # Flags set in the gallery jump the queue: someone is waiting on those.
                drain()
                made = build.make(every[key])
                print(f"[{done}/{len(targets)}] {key}{'' if made else '  (refused by the content filter)'}", flush=True)
                # A long batch runs for hours; keep the review page current as it goes.
                if done % 25 == 0:
                    gallery.write(build.out / "gallery.html", build.icons, every, build.concepts, args.backend)
            if not args.report:
                drain()
            while args.watch:
                if not drain():
                    time.sleep(10)
        except QuotaExhausted as spent:
            # Everything rendered so far is cached; re-running the same command resumes.
            print(f"Daily allowance used up after {max(done - 1, 0)} new picture(s): {spent}", flush=True)
            print("Re-run the same command once the daily allowance resets to continue.", flush=True)
            targets = targets[:max(done - 1, 0)]
            args.max_rerolls = 0  # re-rolls would need the allowance that just ran out

        # Uniqueness over every finished icon on disk, not only this run's, so a new
        # icon cannot quietly duplicate one rendered in an earlier batch. Not for
        # portraits: every bust on black is "alike" to a shape hash, and the pairs would
        # number in the thousands; they are told apart by eye in the gallery.
        for round_ in range(0 if build.portrait else args.max_rerolls + 1):
            prints = {p.stem: fingerprint(p) for p in build.icons.glob("*.png") if p.stem in every}
            # Members of a series are alike on purpose.
            clashes = [clash for clash in collisions(prints, args.max_bits, args.max_colour)
                       if build.series_of(clash[0]) is None or build.series_of(clash[0]) != build.series_of(clash[1])]
            if not clashes or args.report or round_ == args.max_rerolls:
                break
            rerolled = sorted({later for _, later, _, _ in clashes})
            print(f"Uniqueness pass {round_ + 1}: re-rolling {len(rerolled)} picture(s)", flush=True)
            for key in rerolled:
                build.reroll(key)
                build.make(every[key])
        for a, b, bits, colour in clashes:
            print(f"  still alike: {a} / {b} (shape {bits}/256, colour {colour:.0f})")
    finally:
        build.close()

    present = {p.stem for p in build.icons.glob("*.png")}
    missing = sorted(set(every) - present)
    orphans = sorted(present - set(every))
    if build.portrait:
        gaps = portraits.missing_parts(args.repo, args.records)
        print(f"Concepts: {'every' if not gaps else 'not every'} {' and '.join(portraits.PARTS[args.records])} has one"
              f"{' (the rest fall back to their name)' if gaps else ''}")
        for gap in gaps:
            print(f"  concept missing or stale: {gap}")
    else:
        needed = {record.picture or key for key, record in every.items()}
        unconceived = sorted(needed - build.concepts.keys())
        print(f"Concepts: {len(needed) - len(unconceived)}/{len(needed)} pictures have one "
              f"(the rest fall back to their own name and description)")
        for key in sorted(build.concepts.keys() - needed):
            print(f"  concept for a key no longer in the data: {key}")
    print(f"Coverage: {len(present & set(every))}/{len(every)} {args.records} have {'a portrait' if build.portrait else 'an icon'}; "
          f"{len(missing)} missing, {len(orphans)} orphaned (key no longer in the data)")
    for key in orphans:
        print(f"  orphan: {key}")

    if build.refused:
        print(f"Refused by the content filter, reword their concepts: {', '.join(build.refused)}")
    shown = [build.icons / f"{key}.png" for key in targets if (build.icons / f"{key}.png").exists()]
    if shown:
        sheet(shown, build.out / "sheet.png", cell=args.icon_size)
        print(f"Contact sheet: {build.out / 'sheet.png'}")
    page = gallery.write(build.out / "gallery.html", build.icons, every, build.concepts, args.backend)
    print(f"Review gallery: {page}")
    if args.export:
        # Only pictures approved in the gallery reach the game; a mark is the mtime of the
        # picture that was looked at, so a re-render since then is held back until re-approved.
        marks = gallery.reviewed_marks(build.icons)
        approved = sorted(key for key in present & set(every)
                          if marks.get(key) == int((build.icons / f"{key}.png").stat().st_mtime))
        args.export.mkdir(parents=True, exist_ok=True)
        for key in approved:
            src, dest = build.icons / f"{key}.png", args.export / f"{key}.png"
            if args.export_size in (None, args.icon_size):
                shutil.copy2(src, dest)
            else:
                # Downsampled from the approved picture rather than composed afresh at the
                # export size: a separate composition would be a picture nobody reviewed.
                with Image.open(src) as img:
                    img.resize((args.export_size, args.export_size), Image.LANCZOS).save(dest, optimize=True)
        print(f"Exported {len(approved)} approved icons to {args.export} "
              f"({len(present & set(every)) - len(approved)} awaiting review)")


if __name__ == "__main__":
    main()
