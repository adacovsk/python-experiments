"""Read every ability record from a bevy-rpg checkout, reduced to what an icon needs.

The game's ability data lives in `assets/packs/*/data/en/**/*.json` files whose top level is
`{"abilities": {key: record}}`. Each record's mechanics are `{"Kind": {fields}}`
objects (or a bare string for a field-less kind). Nothing here knows any specific
ability: every choice is read off the record's own fields.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import reference
from paths import data_dirs, data_file

TRADITIONS = ("arcane", "divine", "occult", "primal")

# What the conditions the game invented do, written from the game's own rules (the
# doc comments on `Condition` in `src/components/status_effects/condition.rs`): the
# reference has no record for them, so without this their cards would be blank.
GAME_CONDITION_NOTES = json.loads((Path(__file__).resolve().parent / "condition_notes.json").read_text())

# Mechanic kinds whose area lands on the caster's side, by the same reading the game
# makes (`AbilityMechanic::area_side`): the kind itself states harm or help.
HARMFUL = {"Damage", "Debuff", "DamageOverTime", "TerrainHazard", "MultipleAttack", "AuraCondition"}
HEALING = {"Healing", "TemporaryHitPoints"}
BENEFICIAL = {"Buff", "StatBonus", "SkillBonus", "SavingThrowBonus", "ConditionalBonus", "DamageResistance", "AuraEffect"}


@dataclass(frozen=True)
class Ability:
    key: str
    name: str
    description: str
    kind: str  # the record's `type`: "Spell", "Class", "Skill", ...
    traits: tuple[str, ...]
    mechanics: tuple[str, ...]  # mechanic kinds, in authored order
    damage_type: str | None  # the first damage type any mechanic deals
    actions: str  # "1", "2", "3", "reaction", "free", "passive", "long" (an activity or a cast time)
    area: str | None  # "Burst", "Cone", "Line", "Ring"
    # A side stated outright, for records with no mechanics to read it from (conditions).
    stated_side: str | None = None
    # Records that share one picture (an effect's buff and debuff) name it here; the
    # palette, applied when composing, is what tells them apart.
    picture: str | None = None
    # A subject already written out in full (a portrait's, assembled from its parts'
    # concepts), used as is instead of a concept or the description.
    subject: str | None = None
    # The concept parts a portrait's subject is assembled from, as (part, key) pairs
    # (`("ancestry", "dwarf")`), so the gallery can edit the lines it is built from.
    parts: tuple[tuple[str, str], ...] = ()
    # An item's grade on the one ladder every graded family climbs (`GRADES`), 1 for the
    # lowest; 0 for an item that comes in one grade only.
    grade: int = 0
    # An item's Bulk as its record states it (0 negligible, 0.1 light, then whole Bulk),
    # which the composer scales the picture by; None for a record with none.
    bulk: float | None = None
    # Shown under the description on the review page and nowhere else: text that may
    # not reach a prompt (the reference's own wording), which the description can.
    notes: str = ""

    @property
    def shown(self) -> str:
        """What the review page prints beside the picture."""
        return "\n\n".join(x for x in (self.description, self.notes) if x)

    @property
    def tradition(self) -> str | None:
        return next((t for t in self.traits if t in TRADITIONS), None)

    @property
    def side(self) -> str | None:
        """Whether the first mechanic with a side harms, heals or helps."""
        if self.stated_side:
            return self.stated_side
        for kind in self.mechanics:
            if kind in HARMFUL:
                return "harmful"
            if kind in HEALING:
                return "healing"
            if kind in BENEFICIAL:
                return "beneficial"
        return None

    def prompt_subject(self) -> str:
        """The ability's own name and the first clause of its description.

        Numbers are dropped: "20-foot radius" and "+1 circumstance bonus" are rules,
        not imagery, and an image model renders digits as stray glyphs.
        """
        if self.subject:
            return self.subject
        # The clause before the first comma is the image; what follows is usually the
        # rules ("dealing 6d6 fire damage with a basic Reflex save").
        first = drawable(first_sentence(self.description).split(",", 1)[0])
        return f"{self.name}: {first[:140]}" if first else self.name


def first_sentence(text: str) -> str:
    return re.split(r"(?<=[.;:])\s", text.strip(), maxsplit=1)[0]


def drawable(text: str) -> str:
    """`text` without its numbers: an image model renders digits as stray glyphs."""
    text = re.sub(r"\b\d+d\d+\b", "", text)  # dice
    text = re.sub(r"\b(?:within|up to|of)?\s*\d+[- ](?:foot|feet|ft)\b", "", text)  # distances
    text = re.sub(r"[+\-]?\d+", "", text)
    return re.sub(r"\s{2,}", " ", text).strip(" .,;:")


def _activation(value: object) -> str:
    if isinstance(value, dict):
        kind, amount = next(iter(value.items()))
        return str(amount) if kind == "Action" else "long"
    return {"Passive": "passive", "Reaction": "reaction", "FreeAction": "free"}.get(str(value), "long")


def _mechanic(entry: object) -> tuple[str, dict]:
    if isinstance(entry, dict):
        kind, body = next(iter(entry.items()))
        return kind, body if isinstance(body, dict) else {}
    return str(entry), {}


def load(repo: Path) -> dict[str, Ability]:
    """Every ability record under every pack's `data/en`, keyed by its data key."""
    abilities: dict[str, Ability] = {}
    for path in sorted(p for d in data_dirs(repo) for p in d.rglob("*.json")):
        try:
            data = json.loads(path.read_text())
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        records = data.get("abilities") if isinstance(data, dict) else None
        if not isinstance(records, dict):
            continue
        for key, record in records.items():
            if key.endswith("_effect"):
                continue
            mechanics = [_mechanic(entry) for entry in record.get("mechanics", [])]
            damage = next((body["damage_type"] for _, body in mechanics if isinstance(body.get("damage_type"), str)), None)
            area = next((next(iter(body["area"])) for _, body in mechanics if isinstance(body.get("area"), dict)), None)
            abilities[key] = Ability(
                key=key,
                name=_ungraded(record.get("name", key), " "),
                description=record.get("description", ""),
                kind=record.get("type", "General"),
                traits=tuple(record.get("traits", [])),
                mechanics=tuple(kind for kind, _ in mechanics),
                damage_type=damage,
                actions=_activation(record.get("activation", "Passive")),
                area=area,
            )
    return abilities


def load_conditions(repo: Path, sides: dict[str, list[str]]) -> dict[str, Ability]:
    """Every condition in the game's `conditions.json`, as records the same
    pipeline renders. A condition has no mechanics to read harm or help from, so its
    side comes from `sides` (palette.toml's `[condition_side]`); anything it does not
    list is harmful, which is most of them. The game's record is a name and a badge,
    so what the condition does is the reference's text, as `notes` (or, for a condition
    the reference has no record of, `GAME_CONDITION_NOTES`): a description would become
    the prompt of a condition with no concept."""
    data = json.loads(data_file(repo, "conditions.json").read_text())
    side_of = {key: side for side, keys in sides.items() for key in keys}
    return {
        key: Ability(
            key=key, name=entry.get("name", key), description="", kind="Condition",
            traits=(), mechanics=(), damage_type=None, actions="passive", area=None,
            stated_side=side_of.get(key, "harmful"), notes=reference.condition(key) or GAME_CONDITION_NOTES.get(key, ""),
        )
        for key, entry in data["indicators"].items()
    }


def load_effects(repo: Path, conditions: set[str]) -> dict[str, Ability]:
    """Every stat or state a `Buff` or `Debuff` mechanic applies that is not itself a
    condition (those have their own set): `armor_class`, `speed`, `fast_healing`...

    One record per direction the data actually uses, `<key>_buff` and `<key>_debuff`,
    each sided by its mechanic kind, so +AC and -AC share a picture but not a palette.
    The description lists the abilities that apply it, as context for its concept; the
    notes add what each of them says it does, since the names alone ("Overwhelming Blow")
    do not tell a reviewer what the effect is.

    Only ability records are read, never item records. The effect a consumed potion,
    elixir, poison or other item applies is shown with that item's own icon, so it is
    never painted a picture of its own here.
    """
    used: dict[tuple[str, str], dict[str, str]] = {}
    for path in sorted(p for d in data_dirs(repo) for p in d.rglob("*.json")):
        try:
            data = json.loads(path.read_text())
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        records = data.get("abilities") if isinstance(data, dict) else None
        if not isinstance(records, dict):
            continue
        for record in records.values():
            for kind, body in (_mechanic(entry) for entry in record.get("mechanics", [])):
                if kind not in ("Buff", "Debuff") or not isinstance(body.get("effect_type"), str):
                    continue
                base, _, suffix = body["effect_type"].rpartition("_")
                key = base if suffix.isdigit() and base else body["effect_type"]
                if key in conditions or key.replace("_", "-") in conditions:
                    continue
                used.setdefault((key, kind), {})[record.get("name", "")] = record.get("description", "")
    return {
        f"{key}_{kind.lower()}": Ability(
            key=f"{key}_{kind.lower()}",
            name=f"{key.replace('_', ' ').capitalize()} {'up' if kind == 'Buff' else 'down'}",
            description="Applied by: " + ", ".join(sorted(appliers)[:6]),
            kind="Effect", traits=(), mechanics=(kind,), damage_type=None,
            actions="passive", area=None, picture=key,
            notes="\n\n".join(f"{name}: {text}" for name, text in sorted(appliers.items())[:6] if text),
        )
        for (key, kind), appliers in sorted(used.items())
    }


# The game's item data, one file per family under a pack's `data/en/<category>/`, each
# `{"<category>": {key: record}}`: what each category is called on the review page,
# and the object it is, so a record named only "Antiplague" is still painted as a vial.
ITEM_CATEGORIES = {
    "weapons": ("Weapon", "a weapon"),
    "armor": ("Armor", "a suit of armor"),
    "potions": ("Potion", "a magic potion in a glass bottle"),
    "elixirs": ("Elixir", "an alchemical elixir in a stoppered vial"),
    "bombs": ("Bomb", "an alchemical bomb, a sealed flask to be thrown"),
    "poisons": ("Poison", "a small vial of poison"),
    "talismans": ("Talisman", "a small talisman"),
    "worn_items": ("Worn", "a worn magic item"),
    "misc_items": ("Gear", "a piece of adventuring gear"),
    "scrolls": ("Scroll", "a rolled spell scroll"),
    "wands": ("Wand", "a magic wand"),
}
# Every kind an item record takes: the composer frames none of them (`compose.is_item`).
ITEM_KINDS = frozenset(kind for kind, _ in ITEM_CATEGORIES.values()) | {"Shield"}
# One spell's scroll is the same object as any other's: they share one picture, told
# apart by the palette their spell takes.
SPELL_CARRIERS = {"scrolls": "scroll", "wands": "wand"}
# A wand is cut for its spell's tradition, so each tradition has its own picture.
WAND_SUBJECTS = {
    "arcane": "a slender wand of dark polished wood capped with a cut crystal, fine runes etched along its length",
    "divine": "a short wand of pale ivory banded in gold, a small radiant sunburst at its tip",
    "occult": "a crooked wand of blackened bone wound with thread, a single carved eye at its tip",
    "primal": "a gnarled wand of living branch, sprouting leaves and a seed pod at its tip",
}
# The words a graded item's name and key carry ("Antidote (Greater)", `major_acid_flask`),
# lowest first. Every grade is one picture, so the whole family shares it; the grade is
# drawn as a badge instead, since the words alone do not say which outranks which.
# The two top words never meet in one family, so they share the top rung.
GRADES = {"minor": 1, "lesser": 2, "moderate": 3, "greater": 4, "major": 5, "supreme": 6, "true": 6}
# A graded family's member with no grade word is its standard item, between lesser and
# greater (`minstrels_sash` beside `greater_minstrels_sash`).
STANDARD_GRADE = GRADES["moderate"]


def _item_actions(record: dict) -> str:
    """An item's activation cost in `Ability.actions` terms. Items state it as a count
    (`"activation_actions": 1`) or as a single action kind (`"activation": "Action"`),
    not as the ability records' `{"Action": n}`, so `_activation` does not read them."""
    if isinstance(record.get("activation_actions"), int):
        return str(record["activation_actions"])
    return {"Action": "1", "TwoAction": "2", "Reaction": "reaction", "FreeAction": "free",
            "Activity": "long"}.get(str(record.get("activation")), "passive")


def _grade_words(text: str) -> list[int]:
    return [GRADES[w.lower()] for w in re.split(r"[\s_()]+", text) if w.lower() in GRADES]


def _ungraded(text: str, separator: str) -> str:
    words = [w for w in re.split(r"[\s_]+", re.sub(r"\s*\([^)]*\)", "", text)) if w.lower() not in GRADES]
    return separator.join(words) or text


# Fields of an item record that say nothing about what it is or does.
_NOT_FACTS = {"name", "description", "level", "traits", "value_cp", "bulk", "uses", "spell_key", "item_type"}


def _item_facts(record: dict) -> str:
    """One line of what an item with no description says about itself: its level and
    traits, the effects it lists, then its own numbers."""
    effects = [*record.get("ability_text", []),
               *(f"{e.get('effect', '')} {e.get('formula', '')}".strip()
                 for e in record.get("on_consume", []) if isinstance(e, dict))]
    numbers = [f"{field.replace('_', ' ')} {value}" for field, value in record.items()
               if field not in _NOT_FACTS and isinstance(value, (str, int, float)) and not isinstance(value, bool)]
    return " · ".join(x for x in (
        f"Level {record['level']}" if "level" in record else "",
        ", ".join(record.get("traits", [])), *effects, *numbers) if x)


def load_items(repo: Path, spells: dict[str, Ability]) -> dict[str, Ability]:
    """Every item record in the categories `ITEM_CATEGORIES` names.

    Each record names a shared picture: its family (the key without its grade), or
    `scroll` / `wand` for a spell carrier. Every member of a family is painted from one
    subject, the family's own, so the cached picture is not repainted per grade. The
    palette is read off the record where it says something (a weapon's or bomb's damage
    type, a Healing trait) and off the carried spell for a scroll or wand.
    """
    found: dict[str, tuple[str, dict]] = {}
    for category in ITEM_CATEGORIES:
        for path in sorted(p for d in data_dirs(repo) for p in (d / category).rglob(f"*.{category}.json")):
            records = json.loads(path.read_text()).get(category)
            for key, record in (records or {}).items():
                found[key] = (category, record)

    def family_of(key: str, category: str, record: dict) -> str:
        if category == "wands":
            spell = spells.get(record.get("spell_key", ""))
            return f"wand_{spell.tradition}" if spell and spell.tradition in WAND_SUBJECTS else "wand"
        return SPELL_CARRIERS.get(category) or _ungraded(key.removesuffix("_effect"), "_")

    members: dict[str, int] = {}
    for key, (category, record) in found.items():
        if category not in SPELL_CARRIERS:
            family = family_of(key, category, record)
            members[family] = members.get(family, 0) + 1

    # A family's subject comes from its ungraded member, else its first key.
    families: dict[str, str] = {}
    for key in sorted(found):
        category, record = found[key]
        family = family_of(key, category, record)
        if family not in families or key == family:
            kind, noun = ITEM_CATEGORIES[category]
            if family.startswith("wand_"):
                families[family] = WAND_SUBJECTS[family.removeprefix("wand_")]
                continue
            if category in SPELL_CARRIERS:
                families[family] = noun
                continue
            name = drawable(_ungraded(record.get("name") or key.replace("_", " ").title(), " "))
            noun = "a shield" if record.get("category") == "Shield" else record.get("item_type", "").lower() or noun
            # An item's description is all picture ("a long spear with a wide, flat head"),
            # so the whole first sentence is kept, not only its first clause.
            text = drawable(first_sentence(record.get("description", "")))
            families[family] = f"{name}, {noun}: {text[:160]}" if text else f"{name}, {noun}"

    items: dict[str, Ability] = {}
    for key, (category, record) in sorted(found.items()):
        kind = ITEM_CATEGORIES[category][0]
        if record.get("category") == "Shield":
            kind = "Shield"
        traits = tuple(t.lower() for t in record.get("traits", []))
        spell = spells.get(record.get("spell_key", ""))
        damage = record.get("damage_type")
        family = family_of(key, category, record)
        # The name's grade word, else the key's; none at all in a family of several is
        # its standard grade.
        words = _grade_words(record.get("name", "")) or _grade_words(key)
        grade = max(words) if words else STANDARD_GRADE if members.get(family, 0) > 1 else 0
        items[key] = Ability(
            key=key,
            name=_ungraded(record.get("name") or key.replace("_", " ").title(), " "),
            description=record.get("description", "") or (f"Carries {spell.name}" if spell else _item_facts(record)),
            kind=kind,
            traits=spell.traits if spell else traits,
            mechanics=spell.mechanics if spell else (),
            damage_type=spell.damage_type if spell else damage.lower() if isinstance(damage, str) else None,
            actions=_item_actions(record),
            area=None,
            stated_side=None if spell else "healing" if "healing" in traits else None,
            picture=family,
            subject=families[family],
            grade=grade,
            bulk=record.get("bulk"),
        )
    return items
