"""Player, NPC, monster and deity portrait records from a bevy-rpg checkout, as records the
icon pipeline renders.

- **players** — every ancestry × class × sex, keyed `<ancestry>_<class>_<sex>`
  (`dwarf_cleric_female`), and every ancestry × versatile heritage × sex, keyed
  `<ancestry>_<heritage>_<sex>` (`dwarf_changeling_female`): what character creation
  offers. A versatile heritage is a heritage any ancestry may take in place of its own,
  so it is drawn on that ancestry's body and filed in that ancestry's group, with the
  heritage standing where a class would. It takes no class: the game picks a portrait by
  ancestry, heritage and sex, and a class there would multiply the set by sixteen.
- **npcs** — every NPC role × ancestry, keyed `<role>_<ancestry>` (`guard_captain_elf`).
  The game composes an NPC from a role in `npcs.json` and the ancestry it spawns with,
  so this is every NPC it can produce.
- **monsters** — every monster record, keyed by its own key, the file its `portrait`
  field names.
- **deities** — every deity in `deities.json`, keyed by its own key.

A player's or NPC's subject is assembled from per-part concepts in concepts_portraits.json
(`ancestry`, `class`, `role`) rather than written per record: 952 records come from 66
lines, and a new ancestry needs one line, not 60. A part with no concept falls back to
its record's own name. `ancestry_sex` (`dwarf_female`) adds a clause for one sex where
the ancestry line alone pulls the model wrong.

`ancestry_form` holds alternative bodies for an ancestry with more than one
(`leshy_fungus`, `leshy_gourd`): each portrait takes one, picked per key. One line
reading "leaves, flowers or fungus" let the model take the cheapest option every time
— a human with a wreath — so each form is its own concrete line instead.

`heritage`, `heritage_form` and `heritage_dress` are the same three for a versatile
heritage, laid over the ancestry's own: they name only its tells (a changeling's
mismatched eyes), never a body, which the ancestry supplies.

`ancestry_dress` is how that people makes and wears things — materials, motifs, fit —
and it restyles the class or role's kit. Without it the class line is the only thing
describing clothes and gear, so every ancestry's alchemist wore the identical apron and
goggles and only the face changed.

Players and NPCs also take one age, head angle and light from the `variety` lists,
picked per key: with one fixed framing every bust came out the same frontal,
evenly-lit face, and the ancestry was the only thing left to tell them apart.

Monsters and deities share no parts, so each has its own line, in concepts_monsters.json
and concepts_deities.json. A monster's record carries no description, so one without a
concept falls back to its name, size and traits; a deity's does, and it is the game's own
text and mostly imagery, so a deity without a concept falls back to its name and that.

A player's or NPC's description, what the gallery shows beside its picture, leads with
what this one portrait drew from the lists (age, body, angle, light), which its name
does not say and a reviewer needs to judge the picture, then what the game says about
its ancestry and its class or role.

A monster's description is its own facts
(size, traits, attacks, movement) and the lore of the reference record it was built
from. A name alone ("festrog") says nothing about what the picture should show, to a
reviewer or to the model. The lore is read from the reference checkout at load and
only displayed: it is the publisher's text and may name the creature differently from
the game, so it never goes into a prompt, a concept file or the game.
"""
from __future__ import annotations

import json
import re
import zlib
from pathlib import Path

from abilities import Ability, drawable
from paths import REFERENCE, data_dirs, data_file
from reference import plain

HERE = Path(__file__).resolve().parent
CONCEPT_FILE = HERE / "concepts_portraits.json"
MONSTER_CONCEPT_FILE = HERE / "concepts_monsters.json"
DEITY_CONCEPT_FILE = HERE / "concepts_deities.json"
# Parts that are a whole subject, one line per record in a flat file of their own,
# rather than a table of concepts_portraits.json that several records draw on.
OWN_FILES = {"monster": MONSTER_CONCEPT_FILE, "deity": DEITY_CONCEPT_FILE}
SEXES = ("male", "female")


# Parts concepts_portraits.json holds; the gallery may edit any of them.
PORTRAIT_PARTS = ("ancestry", "ancestry_form", "ancestry_sex", "ancestry_dress",
                  "heritage", "heritage_form", "heritage_dress", "class", "role")
# The `variety` lists a portrait's framing is picked from. Each entry is a part keyed by
# its position in the list (`("angle", "3")`), so the gallery edits the line a portrait
# drew the same way as any other part. A position, not a name: the pick is by position,
# so an entry is reworded in place and never removed, or every later pick would shift.
VARIETY_PARTS = ("angle", "light")


def _dress(parts: dict[str, dict[str, str]], a_key: str) -> str:
    """The clause that restyles a class or role's kit in this ancestry's own make."""
    line = parts["ancestry_dress"].get(a_key)
    return f"their clothing and gear made in their own people's style, {line}" if line else ""


def _form(parts: dict[str, dict[str, str]], key: str, a_key: str, part: str = "ancestry_form") -> str | None:
    """The `part` key (`ancestry_form`, `heritage_form`) this portrait takes, if `a_key`
    has any there: stable per key."""
    forms = sorted(k for k in parts[part] if k.startswith(f"{a_key}_"))
    # `ancestry_form` keeps its original "form" seed: a new seed would re-pick the form of
    # every existing portrait, and with it the prompt of every one not yet approved.
    seed = "form" if part == "ancestry_form" else part
    return forms[zlib.crc32(f"{key}:{seed}".encode()) % len(forms)] if forms else None


def _file() -> dict:
    return json.loads(CONCEPT_FILE.read_text()) if CONCEPT_FILE.exists() else {}


def concepts() -> dict[str, dict[str, str]]:
    parts = _file()
    variety = parts.get("variety", {})
    return {**{part: parts.get(part, {}) for part in PORTRAIT_PARTS},
            **{part: {str(i): line for i, line in enumerate(variety.get(part, []))} for part in VARIETY_PARTS}}


class Variety:
    """One age, head angle and light per portrait, from the `variety` lists: stable per
    key, and picked independently per list so they do not move in lockstep."""

    def __init__(self) -> None:
        variety = _file().get("variety", {})
        # An ancestry's own age list replaces the shared one: human adventurers are young
        # or middle-aged, and the shared list's "old" plus the style's "gaunt and grim"
        # painted a third of them as greybeards.
        self.ages: dict[str, list[str]] = variety.get("age_by_ancestry", {})
        self.lists: dict[str, list[str]] = {k: v for k, v in variety.items() if isinstance(v, list)}

    def slot(self, key: str, name: str, count: int) -> int:
        return zlib.crc32(f"{key}:{name}".encode()) % count

    def pick(self, key: str, name: str, options: list[str] | None = None) -> str:
        options = options or self.lists.get(name) or [""]
        return options[self.slot(key, name, len(options))]

    def parts(self, key: str) -> tuple[tuple[str, str], ...]:
        """The `variety` entries this portrait's framing was picked from, as editable parts."""
        return tuple((name, str(self.slot(key, name, len(self.lists[name]))))
                     for name in VARIETY_PARTS if self.lists.get(name))

    def age(self, key: str, ancestry: str) -> str:
        return self.pick(key, "age", self.ages.get(ancestry))

    def who(self, key: str, ancestry: str, *words: str) -> str:
        """"an old male dwarf" / "a female elf": the article agrees with the first word."""
        phrase = " ".join(w for w in (self.age(key, ancestry), *words) if w)
        return f"{'an' if phrase[0] in 'aeiou' else 'a'} {phrase}"

    def framing(self, key: str) -> str:
        return ", ".join(x for x in (self.pick(key, "angle"), self.pick(key, "light")) if x)


def _merged(repo: Path, folder: str, table: str | None = None) -> dict[str, dict]:
    """Every record under every pack's `data/en/<folder>/*.json`, from the file's top-level
    `table` (default: the folder's own name, `{folder: {key: record}}`)."""
    merged: dict[str, dict] = {}
    for path in sorted(p for d in data_dirs(repo) for p in (d / folder).glob("*.json")):
        merged.update(json.loads(path.read_text()).get(table or folder, {}))
    return merged


def _versatile(repo: Path) -> dict[str, dict]:
    """Every versatile heritage: the ancestries dataset keeps them in their own table,
    since they are not ancestries."""
    return _merged(repo, "ancestries", "versatile_heritages")


def _roles(repo: Path) -> dict[str, dict]:
    return json.loads(data_file(repo, "npcs.json").read_text())


def _look(part: dict[str, str], key: str, fallback: str) -> str:
    return part.get(key) or fallback


def _card(vary: Variety, key: str, a_key: str, form: str | None, *about: tuple[str, str]) -> str:
    """What the gallery shows beside a player or NPC portrait. The picks come first: a
    card clamps its text to a few lines, and they are what its name leaves out."""
    asked = " · ".join(x for x in (
        vary.age(key, a_key),
        form.removeprefix(f"{a_key}_").replace("_", " ") if form else "",
        vary.framing(key)) if x)
    return "\n\n".join(x for x in (
        asked[:1].upper() + asked[1:], *(f"{name}: {text}" for name, text in about if text)) if x)


def _role_facts(role: dict) -> str:
    """One line of what a role's record says about who this is: an NPC role has no prose."""
    cls = (role.get("class") or "").replace("_", " ")
    kit = [str(item).replace("_", " ") for item in role.get("equipment", {}).values() if item]
    return " · ".join(x for x in (
        f"level {role['level']} {cls}".strip() if "level" in role else cls,
        ", ".join(role.get("traits", [])),
        role.get("primary_faction", ""),
        f"serves {role['deity'].replace('_', ' ')}" if role.get("deity") else "",
        f"carries {', '.join(kit)}" if kit else "") if x)


def load_players(repo: Path) -> dict[str, Ability]:
    parts, vary = concepts(), Variety()
    ancestries, classes = _merged(repo, "ancestries"), _merged(repo, "classes")
    heritages = _versatile(repo)
    records = {}
    for a_key, ancestry in ancestries.items():
        records.update(_heritage_players(parts, vary, a_key, ancestry, heritages))
        for c_key, cls in classes.items():
            for sex in SEXES:
                key = f"{a_key}_{c_key}_{sex}"
                extra = parts["ancestry_sex"].get(f"{a_key}_{sex}")
                form = _form(parts, key, a_key)
                records[key] = Ability(
                    key=key, name=f"{ancestry['name']} {cls['name']} ({sex})",
                    description=_card(vary, key, a_key, form,
                                      (ancestry["name"], ancestry.get("description", "")),
                                      (cls["name"], cls.get("description", ""))),
                    kind=f"Players · {ancestry['name']}", traits=(), mechanics=(), damage_type=None,
                    actions="passive", area=None,
                    subject="; ".join(x for x in (
                        # "a female leshy", not "a leshy woman": a noun outweighs the
                        # ancestry, so "woman" painted every leshy as a human with a
                        # wreath. Where the adjective loses to the ancestry's own pull
                        # (beards on dwarf women), `ancestry_sex` says it outright.
                        f"{vary.who(key, a_key, sex, ancestry['name'].lower(), cls['name'].lower())}: "
                        f"{_look(parts['ancestry'], a_key, ancestry['name'].lower())}",
                        parts["ancestry_form"].get(form, ""),
                        extra,
                        # Dress before the kit: the earlier clause wins, and the kit's
                        # "long robes" overrode a leshy's "barely any clothing".
                        _dress(parts, a_key),
                        _look(parts["class"], c_key, cls["name"].lower()),
                        vary.framing(key)) if x),
                    parts=(("ancestry", a_key), *((("ancestry_form", form),) if form else ()),
                           ("ancestry_sex", f"{a_key}_{sex}"), ("class", c_key), ("ancestry_dress", a_key),
                           *vary.parts(key)),
                )
    return records


def _heritage_players(parts: dict[str, dict[str, str]], vary: Variety, a_key: str, ancestry: dict,
                      heritages: dict[str, dict]) -> dict[str, Ability]:
    """This ancestry's portraits for each versatile heritage and sex: its own body and
    dress with the heritage's tells laid over, and no class."""
    records = {}
    for h_key, heritage in heritages.items():
        for sex in SEXES:
            key = f"{a_key}_{h_key}_{sex}"
            form = _form(parts, key, a_key)
            h_form = _form(parts, key, h_key, "heritage_form")
            h_dress = parts["heritage_dress"].get(h_key)
            records[key] = Ability(
                key=key, name=f"{ancestry['name']} {heritage['name']} ({sex})",
                description=_card(vary, key, a_key, form,
                                  (ancestry["name"], ancestry.get("description", "")),
                                  (heritage["name"], heritage.get("description", ""))),
                kind=f"Players · {ancestry['name']}", traits=(), mechanics=(), damage_type=None,
                actions="passive", area=None,
                subject="; ".join(x for x in (
                    # The heritage is named as one more adjective on the one figure, like
                    # the class on a class portrait: "a female dwarf changeling", whose
                    # body is the dwarf line's and whose tells are the heritage line's.
                    f"{vary.who(key, a_key, sex, ancestry['name'].lower(), heritage['name'].lower())}: "
                    f"{_look(parts['ancestry'], a_key, ancestry['name'].lower())}",
                    parts["ancestry_form"].get(form, ""),
                    parts["ancestry_sex"].get(f"{a_key}_{sex}"),
                    _look(parts["heritage"], h_key, heritage["name"].lower()),
                    parts["heritage_form"].get(h_form, ""),
                    _dress(parts, a_key),
                    f"with touches of their other lineage: {h_dress}" if h_dress else "",
                    vary.framing(key)) if x),
                parts=(("ancestry", a_key), *((("ancestry_form", form),) if form else ()),
                       ("ancestry_sex", f"{a_key}_{sex}"), ("heritage", h_key),
                       *((("heritage_form", h_form),) if h_form else ()), ("ancestry_dress", a_key),
                       *((("heritage_dress", h_key),) if h_dress else ()), *vary.parts(key)),
            )
    return records


def load_npcs(repo: Path) -> dict[str, Ability]:
    parts, vary = concepts(), Variety()
    ancestries, roles = _merged(repo, "ancestries"), _roles(repo)
    records = {}
    for r_key, role in roles.items():
        for a_key, ancestry in ancestries.items():
            key = f"{r_key}_{a_key}"
            form = _form(parts, key, a_key)
            records[key] = Ability(
                key=key, name=f"{ancestry['name']} {role['name']}",
                description=_card(vary, key, a_key, form,
                                  (role["name"], _role_facts(role)),
                                  (ancestry["name"], ancestry.get("description", ""))),
                kind=f"NPCs · {role['name']}", traits=(), mechanics=(), damage_type=None,
                actions="passive", area=None,
                subject="; ".join(x for x in (
                    # The role is named here, on the one figure, and its line starts at
                    # the clothing ("in plain vestments..."): a line opening with its own
                    # noun ("a village priest in...") painted a second, human figure
                    # beside the ancestry's.
                    f"{vary.who(key, a_key, ancestry['name'].lower(), role['name'].lower())}: "
                    f"{_look(parts['ancestry'], a_key, ancestry['name'].lower())}",
                    parts["ancestry_form"].get(form, ""),
                    _dress(parts, a_key),
                    _look(parts["role"], r_key, role["name"].lower()),
                    vary.framing(key)) if x),
                parts=(("ancestry", a_key), *((("ancestry_form", form),) if form else ()),
                       ("role", r_key), ("ancestry_dress", a_key), *vary.parts(key)),
            )
    return records


def _monsters(repo: Path) -> dict[str, tuple[str, dict]]:
    """Every monster record, with its home environment: the first its `spawn_terrain` lists
    (`plains`), or `unbound` for one the terrain spawner never places."""
    found = {}
    for path in sorted(p for d in data_dirs(repo) for p in (d / "monsters").rglob("*.monsters.json")):
        for key, record in json.loads(path.read_text()).items():
            environments = (record.get("spawn_terrain") or {}).get("environments") or ["unbound"]
            found[key] = (environments[0], record)
    return found


def own_concepts(part: str) -> dict[str, str]:
    """The lines of a part that has a file of its own (`OWN_FILES`): record key -> line."""
    path = OWN_FILES[part]
    return json.loads(path.read_text()) if path.exists() else {}


def all_concepts() -> dict[str, dict[str, str]]:
    """Every portrait set's lines by part, whichever file they live in."""
    return {**concepts(), **{part: own_concepts(part) for part in OWN_FILES}}


def _lore(repo: Path) -> dict[str, str]:
    """key -> the lore of the reference record a monster was built from, headed by that
    record's own name where the game calls the creature something else.

    `scripts/monster_provenance.json` in the game checkout names each monster's source
    record; a monster with none there, or with no reference checkout, has no lore."""
    provenance = repo / "scripts" / "monster_provenance.json"
    if REFERENCE is None or not provenance.exists():
        return {}
    lore = {}
    for key, source in json.loads(provenance.read_text()).items():
        path = REFERENCE / "packs" / "pf2e" / source.get("pack", "") / source.get("file", "")
        if not path.is_file():
            continue
        record = json.loads(path.read_text())
        text = plain(record.get("system", {}).get("details", {}).get("publicNotes", ""))
        renamed = re.sub(r"[^a-z0-9]+", "_", record["name"].lower()).strip("_") != key
        lore[key] = "\n\n".join(x for x in (f"In the reference: {record['name']}" if renamed else "", text) if x)
    return lore


def _facts(record: dict) -> str:
    """One line of what the record itself says about the body: size, traits, attacks, movement."""
    traits = [t for t in record.get("traits", []) if t != record.get("size")]
    attacks = [name.replace("_", " ") for name in record.get("natural_attacks", {})]
    speeds = [f"{mode} {feet} ft" for mode, feet in record.get("speeds", {}).items() if feet]
    return " · ".join(x for x in (
        " ".join([record.get("size", ""), *traits]).strip().capitalize(),
        f"level {record['level']}" if "level" in record else "",
        f"attacks: {', '.join(attacks)}" if attacks else "",
        ", ".join(speeds)) if x)


def load_monsters(repo: Path) -> dict[str, Ability]:
    written = own_concepts("monster")
    lore = _lore(repo)
    records = {}
    for key, (environment, record) in _monsters(repo).items():
        traits = ", ".join(t for t in record.get("traits", []) if t != record.get("size"))
        fallback = f"a {record.get('size', '')} {record['name'].lower()}, {traits}".replace("  ", " ")
        records[key] = Ability(
            key=key, name=record["name"], kind=f"Monsters · {environment.capitalize()}",
            description="\n\n".join(x for x in (_facts(record), lore.get(key, "")) if x),
            traits=(), mechanics=(), damage_type=None, actions="passive", area=None,
            subject=written.get(key) or fallback,
            parts=(("monster", key),),
        )
    return records


def _deities(repo: Path) -> dict[str, dict]:
    return json.loads(data_file(repo, "deities.json").read_text())["deities"]


def _creed(record: dict) -> str:
    """One line of what a deity's record says beyond its description: what a picture of
    it may carry or allude to."""
    weapon = record.get("favoured_weapon")
    weapon = weapon.get("weapon") if isinstance(weapon, dict) else weapon
    lists = (("domains", record.get("domains", [])), ("edicts", record.get("edicts", [])),
             ("anathema", [entry["tag"] for entry in record.get("anathema", [])]))
    return " · ".join(x for x in (
        f"favoured weapon: {weapon}" if weapon else "",
        *(f"{name}: {', '.join(values)}" for name, values in lists if values),
        (record.get("sanctification") or {}).get("kind", "")) if x).replace("_", " ")


def load_deities(repo: Path) -> dict[str, Ability]:
    written = own_concepts("deity")
    records = {}
    for key, record in _deities(repo).items():
        description = record.get("description", "")
        records[key] = Ability(
            key=key, name=record["name"], kind="Deities",
            description="\n\n".join(x for x in (description, _creed(record)) if x),
            traits=(), mechanics=(), damage_type=None, actions="passive", area=None,
            subject=written.get(key) or ": ".join(x for x in (record["name"], drawable(description)) if x),
            parts=(("deity", key),),
        )
    return records


# The concept parts each portrait set is assembled from.
PARTS = {"players": ("ancestry", "heritage", "class"), "npcs": ("ancestry", "role"), "monsters": ("monster",),
         "deities": ("deity",)}


def missing_parts(repo: Path, records: str) -> list[str]:
    """`part/key` for every part of this set with no concept yet, and stale ones."""
    parts = all_concepts()
    sources = {"ancestry": lambda: _merged(repo, "ancestries"), "heritage": lambda: _versatile(repo),
               "class": lambda: _merged(repo, "classes"),
               "role": lambda: _roles(repo), "monster": lambda: _monsters(repo),
               "deity": lambda: _deities(repo)}
    wanted = {part: set(sources[part]()) for part in PARTS[records]}
    missing = [f"{part}/{key}" for part, keys in wanted.items() for key in sorted(keys - parts[part].keys())]
    stale = [f"{part}/{key} (no longer in the data)" for part, keys in wanted.items()
             for key in sorted(parts[part].keys() - keys)]
    return missing + stale
