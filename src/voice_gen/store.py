"""The working set of takes, shared by the build and the live gallery.

    $VOICE_GEN_OUT/
      plan.zip                    the game's latest plan (plan.py)
      cast/<voice>/<n>.wav|.json  candidate voices from design mode, with how each was made
      cast/<voice>/discarded/     candidates deleted in the gallery, kept so numbers are never reused
      cast/<voice>/preview/<n>.wav|.json  an English line cloned from a candidate cast in another
                                  language, with the voice's accent, so the accent is heard before choosing
      chosen.json                 voice -> the candidate approved as its reference
      overrides.json              voice -> {voice, n}: another voice's candidate used in place of its own
      references/<voice>.flac     the game's current reference for a voice, unpacked from the plan
      takes/<voice>/<line>.wav|.json   the latest take of each clip, with its provenance
      replaced/<voice>/<line>.<stamp>.wav  takes a regeneration replaced
      casting.json                voice -> a casting description edited in the gallery
      directions.json             clip -> an acting direction edited in the gallery
      tempos.json                 clip or cast/<voice>/<n> -> a speed set in the gallery (tempo.py)
      reviewed.json               clip -> the mtime of the take that was approved
      exported.json               what the game has already ingested
      queue/                      flags set in the gallery (Queue)

Review marks are the mtime of the take that was looked at, as in the icon review,
so a regenerated take comes back up for review on its own.
"""

from __future__ import annotations

import functools
import json
import os
import time
from pathlib import Path

import plan as plans
from tempo import tempo

# A take sampled the way the official Space does: temperature 1, top-p 0.9.
TEMPERATURE, TOP_P = 1.0, 0.9


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def write_atomically(path: Path, data: bytes) -> None:
    """Readers (the gallery, another build) see the old file or the new one, never half."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.part")
    temporary.write_bytes(data)
    os.replace(temporary, path)


def write_json(path: Path, data: object) -> None:
    write_atomically(path, (json.dumps(data, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode())


def read_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


class Queue:
    """Work flagged in the gallery: one file per item in `queue/`, named `take~<voice>~<line>`
    or `cast~<voice>`. A build claims a flag by renaming it to `<name>@<pid>` (atomic, so
    two builds never take the same one) and deletes it when the work is in. A flag whose
    work failed becomes `<name>@refused`, holding the reason, until someone acts on it."""

    def __init__(self, directory: Path):
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def take(clip_key: str) -> str:
        return "take~" + clip_key.replace("/", "~", 1)

    @staticmethod
    def cast(voice: str) -> str:
        return f"cast~{voice}"

    @staticmethod
    def preview(voice: str, n: int) -> str:
        return f"preview~{voice}~{n}"

    def flag(self, name: str, request: dict | None = None) -> None:
        (self.directory / f"{name}@refused").unlink(missing_ok=True)
        if request is None and any(self.directory.glob(f"{name}@*")):
            return  # already being made; a second flag would only repeat it
        temporary = self.directory / f".{name}.{os.getpid()}"
        temporary.write_text(json.dumps(request or {}))
        os.replace(temporary, self.directory / name)

    def unflag(self, name: str) -> None:
        (self.directory / name).unlink(missing_ok=True)
        (self.directory / f"{name}@refused").unlink(missing_ok=True)

    def state(self, name: str) -> str | None:
        """queued / rendering / refused, or None when nothing is asked of it."""
        return self.states().get(name)

    def states(self) -> dict[str, str]:
        """Every flagged name's state from one listing of the queue. A caller asking about
        thousands of clips reads this once rather than globbing per clip."""
        rank = {"queued": 0, "refused": 1, "rendering": 2}
        found: dict[str, str] = {}
        for path in self.directory.iterdir():
            if path.name.startswith("."):
                continue
            name, at, suffix = path.name.rpartition("@")
            state = "queued" if not at else "refused" if suffix == "refused" else "rendering" if suffix.isdigit() else None
            name = name if at else path.name
            if state and (name not in found or rank[state] < rank[found[name]]):
                found[name] = state
        return found

    def refusal(self, name: str) -> str:
        path = self.directory / f"{name}@refused"
        return path.read_text() if path.exists() else ""

    def flagged(self) -> list[str]:
        self.recover()
        return sorted(p.name for p in self.directory.iterdir() if "@" not in p.name and not p.name.startswith("."))

    def recover(self) -> None:
        """Release claims whose process is gone, so their flags go back in the queue."""
        for claimed in self.directory.glob("*@*"):
            name, _, pid = claimed.name.rpartition("@")
            if pid.isdigit() and not alive(int(pid)):
                try:
                    os.rename(claimed, self.directory / name)
                except FileNotFoundError:
                    pass

    def claim(self, name: str) -> tuple[Path, dict] | None:
        claimed = self.directory / f"{name}@{os.getpid()}"
        try:
            os.rename(self.directory / name, claimed)
        except FileNotFoundError:
            return None
        text = claimed.read_text().strip()
        return claimed, (json.loads(text) if text else {})

    def done(self, claimed: Path) -> None:
        claimed.unlink(missing_ok=True)

    def release(self, claimed: Path, name: str) -> None:
        """Put a claim back unfinished (allowance ran out), so the flag stays up."""
        os.rename(claimed, self.directory / name)

    def refuse(self, claimed: Path, name: str, reason: str) -> None:
        claimed.unlink(missing_ok=True)
        self.mark_refused(name, reason)

    def mark_refused(self, name: str, reason: str) -> None:
        """Record that work nobody flagged failed, so an unattended run moves past it."""
        (self.directory / f"{name}@refused").write_text(reason)


class Store:
    def __init__(self, out: Path):
        self.out = out
        self.queue = Queue(out / "queue")
        self._plan: tuple[int, plans.Plan] | None = None
        # clip key -> its take's record and the mtime of the file it was parsed from.
        self._records: dict[str, tuple[int, dict]] = {}

    def read(self, name: str) -> dict:
        """One of the gallery's files, to look things up in and not to change."""
        return read_json(self.out / name)

    def reading(self) -> Reading:
        """This store as it is at this moment, for one pass over every voice or clip."""
        return Reading(self)

    # The plan -------------------------------------------------------------------------

    @property
    def plan_path(self) -> Path:
        return self.out / "plan.zip"

    def plan(self) -> plans.Plan:
        stamp = self.plan_path.stat().st_mtime_ns
        if self._plan is None or self._plan[0] != stamp:
            loaded = plans.read(self.plan_path)
            for voice, flac in loaded.references.items():
                path = self.out / "references" / f"{voice}.flac"
                if not path.exists() or path.read_bytes() != flac:
                    write_atomically(path, flac)
            self._plan = (stamp, loaded)
        return self._plan[1]

    # Voices -----------------------------------------------------------------------------

    def description(self, voice: str) -> str:
        return self.read("casting.json").get(voice) or self.plan().voices[voice]["casting_description"]

    def candidates(self, voice: str) -> list[dict]:
        """Every candidate voice for `voice`, oldest first, each its record plus `n`, `wav`, `mtime`."""
        found = []
        for meta in (self.out / "cast" / voice).glob("*.json"):
            wav = meta.with_suffix(".wav")
            if wav.exists():
                found.append({**json.loads(meta.read_text()), "n": int(meta.stem), "wav": wav, "mtime": wav.stat().st_mtime_ns,
                              "preview": self.preview(voice, int(meta.stem))})
        return sorted(found, key=lambda c: c["n"])

    def preview_paths(self, voice: str, n: int) -> tuple[Path, Path]:
        base = self.out / "cast" / voice / "preview" / str(n)
        return base.with_suffix(".wav"), base.with_suffix(".json")

    def preview(self, voice: str, n: int) -> dict | None:
        """The accented English line cloned from candidate `n` of `voice`, if one was made."""
        wav, meta = self.preview_paths(voice, n)
        if not (wav.exists() and meta.exists()):
            return None
        return {**json.loads(meta.read_text()), "wav": wav, "mtime": wav.stat().st_mtime_ns}

    def save_preview(self, voice: str, n: int, wav_bytes: bytes, record: dict) -> None:
        wav, meta = self.preview_paths(voice, n)
        write_json(meta, record)
        write_atomically(wav, wav_bytes)

    def next_candidate(self, voice: str) -> int:
        # Discarded ones count, so a number always names the same take.
        directory = self.out / "cast" / voice
        existing = [int(p.stem) for p in (*directory.glob("*.json"), *directory.glob("discarded/*.json"))]
        return max(existing, default=0) + 1

    def discard_candidate(self, voice: str, n: int) -> None:
        """Take a candidate out of the gallery, into `discarded/` rather than deleting it."""
        directory = self.out / "cast" / voice
        (directory / "discarded").mkdir(parents=True, exist_ok=True)
        for suffix in (".wav", ".json"):
            source = directory / f"{n}{suffix}"
            if source.exists():
                os.replace(source, directory / "discarded" / source.name)
        for source in self.preview_paths(voice, n):
            if source.exists():
                (directory / "discarded" / "preview").mkdir(parents=True, exist_ok=True)
                os.replace(source, directory / "discarded" / "preview" / source.name)
        self.queue.unflag(Queue.preview(voice, n))

    def chosen(self, voice: str) -> dict | None:
        """The candidate approved in the gallery as this voice, if it is still on disk."""
        n = self.read("chosen.json").get(voice)
        return next((c for c in self.candidates(voice) if c["n"] == n), None)

    def override(self, voice: str) -> dict | None:
        """The other voice's candidate that `voice` uses in place of its own, if one is set
        and still on disk; the candidate's record plus `source`, the voice it was cast for."""
        found = self.read("overrides.json").get(voice)
        if not found:
            return None
        candidate = next((c for c in self.candidates(found["voice"]) if c["n"] == found["n"]), None)
        return {**candidate, "source": found["voice"]} if candidate else None

    # Speeds (tempo.py) --------------------------------------------------------------------

    @staticmethod
    def candidate_key(voice: str, n: int) -> str:
        return f"cast/{voice}/{n}"

    def candidate_tempo(self, voice: str, candidate: dict) -> float | None:
        """The speed of candidate `candidate` of `voice`: the one set in the gallery, else
        measured from its English, which is its preview when it was cast in another language.
        None while it has neither."""
        chosen = self.read("tempos.json").get(self.candidate_key(voice, candidate["n"]))
        if chosen:
            return chosen
        heard = candidate["preview"]
        if heard:
            return tempo(heard["wav"], heard["text"])
        if self.plan().voices[voice].get("casting_transcript"):
            return None
        return tempo(candidate["wav"], candidate["transcript"])

    def voice_source(self, voice: str) -> tuple[str, dict] | None:
        """The candidate `voice` is cloned from and the voice it was cast for, if it is on disk."""
        override = self.override(voice)
        if override:
            return override["source"], override
        chosen = self.chosen(voice)
        return (voice, chosen) if chosen else None

    def voice_tempo(self, voice: str) -> float | None:
        """The speed of every line of `voice` that has none of its own."""
        source = self.voice_source(voice)
        return self.candidate_tempo(*source) if source else None

    def take_tempo(self, clip: plans.Clip, take: dict) -> float:
        return (self.read("tempos.json").get(clip.key) or self.voice_tempo(clip.voice)
                or tempo(take["wav"], clip.text))

    def set_tempo(self, key: str, factor: float | None) -> None:
        """Set the speed of a clip or a candidate (`candidate_key`), or None to go back to the
        one it has by itself. Takes it changes that the game already has are due for export again."""
        tempos = read_json(self.out / "tempos.json")
        if factor is None:
            tempos.pop(key, None)
        else:
            tempos[key] = factor
        write_json(self.out / "tempos.json", tempos)
        exported = read_json(self.out / "exported.json")
        stamps = exported.get("takes", {})
        clips = self.plan().clips
        followers = {voice for voice in {clips[k].voice for k in stamps if k in clips}
                     if (source := self.voice_source(voice)) and self.candidate_key(source[0], source[1]["n"]) == key}
        changed = [k for k in stamps if k == key or (k in clips and k not in tempos and clips[k].voice in followers)]
        if changed:
            exported["takes"] = {k: v for k, v in stamps.items() if k not in changed}
            write_json(self.out / "exported.json", exported)

    def overridden_by(self, voice: str, n: int) -> list[str]:
        """The voices that use candidate `n` of `voice` in place of their own."""
        return sorted(target for target, found in self.read("overrides.json").items()
                      if found == {"voice": voice, "n": n})

    def reference(self, voice: str) -> dict | None:
        """The voice every take of `voice` is cloned from: another voice's candidate it is set
        to use, else a candidate approved here, else the game's own. `{wav, transcript,
        pcm_sha256, record}`; `record` is the reference record to export, None when the game
        already has it."""
        chosen = self.override(voice) or self.chosen(voice)
        game = self.plan().voices.get(voice, {}).get("reference")
        if chosen and (game is None or chosen["pcm_sha256"] != game["pcm_sha256"]):
            record = {k: chosen[k] for k in ("voice_key", "transcript", "casting_description", "origin", "sampling",
                                             "model", "generated_at", "pcm_sha256")}
            # The record names the voice it becomes, even when it was cast for another.
            record["voice_key"] = voice
            return {"wav": chosen["wav"], "transcript": chosen["transcript"], "pcm_sha256": chosen["pcm_sha256"], "record": record}
        if game is not None:
            return {"wav": self.out / "references" / f"{voice}.flac", "transcript": game["transcript"],
                    "pcm_sha256": game["pcm_sha256"], "record": None}
        return None

    # Takes ------------------------------------------------------------------------------

    def take_paths(self, clip_key: str) -> tuple[Path, Path]:
        voice, line_id = clip_key.split("/", 1)
        base = self.out / "takes" / voice / line_id
        return base.with_name(f"{line_id}.wav"), base.with_name(f"{line_id}.json")

    def take(self, clip_key: str) -> dict | None:
        wav, meta = self.take_paths(clip_key)
        if not (wav.exists() and meta.exists()):
            return None
        return {**json.loads(meta.read_text()), "wav": wav, "mtime": wav.stat().st_mtime_ns}

    def takes(self) -> dict[str, dict]:
        """Every take on disk by clip key, each as `take` gives it. One listing per voice,
        and only a record that changed is parsed again: asking `take` about each of the
        thousands of clips takes seconds."""
        found = {}
        root = self.out / "takes"
        for directory in os.scandir(root) if root.exists() else ():
            files = {entry.name: entry for entry in os.scandir(directory)}
            for name, meta in files.items():
                line_id, suffix = os.path.splitext(name)
                wav = files.get(f"{line_id}.wav")
                if suffix != ".json" or wav is None:
                    continue
                key = f"{directory.name}/{line_id}"
                try:
                    stamp, mtime = meta.stat().st_mtime_ns, wav.stat().st_mtime_ns
                    if self._records.get(key, (None,))[0] != stamp:
                        self._records[key] = (stamp, json.loads(Path(meta.path).read_text()))
                except FileNotFoundError:  # being replaced this moment
                    continue
                found[key] = {**self._records[key][1], "wav": Path(wav.path), "mtime": mtime}
        return found

    def save_take(self, clip_key: str, wav_bytes: bytes, record: dict) -> None:
        wav, meta = self.take_paths(clip_key)
        if wav.exists():
            voice, line_id = clip_key.split("/", 1)
            keep = self.out / "replaced" / voice / f"{line_id}.{time.strftime('%Y%m%dT%H%M%S')}.wav"
            keep.parent.mkdir(parents=True, exist_ok=True)
            os.replace(wav, keep)
        write_json(meta, record)
        write_atomically(wav, wav_bytes)

    def direction(self, clip_key: str) -> str:
        return self.read("directions.json").get(clip_key, "")

    def state(self, clip: plans.Clip, flags: dict[str, str] | None = None) -> str:
        """Where a clip stands: queued / rendering / refused / missing / stale / review /
        approved / in game. `flags` is `Queue.states()`, read once by a caller asking
        about many clips."""
        flag = (self.queue.states() if flags is None else flags).get(Queue.take(clip.key))
        if flag:
            return flag
        take = self.take(clip.key)
        if take is None:
            return "in game" if clip.status == "current" else "missing"
        exported = self.read("exported.json").get("takes", {})
        reference = self.reference(clip.voice)
        if take["text_sha256"] != clip.text_sha256 or reference is None or take["reference_pcm_sha256"] != reference["pcm_sha256"]:
            return "in game" if clip.status == "current" else "stale"
        if exported.get(clip.key) == take["mtime"] and clip.status == "current":
            return "in game"
        if self.read("reviewed.json").get(clip.key) == take["mtime"]:
            return "approved"
        return "review"


class Reading(Store):
    """A `Store` that reads each thing once, for a pass over every voice or clip: many
    clips share a voice, and a voice is worked out from several files. Made for one pass
    and dropped, so nothing it remembers outlives a change; nothing is written through it."""

    def __init__(self, store: Store):
        self.out, self.queue, self._records = store.out, store.queue, store._records
        self._plan = (0, store.plan())
        self._takes = store.takes()
        for name in ("read", "candidates", "override", "reference", "voice_tempo"):
            setattr(self, name, functools.cache(getattr(self, name)))

    def plan(self) -> plans.Plan:
        return self._plan[1]

    def take(self, clip_key: str) -> dict | None:
        return self._takes.get(clip_key)
