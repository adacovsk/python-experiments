"""Compose a finished icon from a greyscale glyph render and the ability's own data
(and a portrait from its render alone: `compose_portrait`).

Layers, back to front:
- **frame** — a shape per ability type (`[frame]` in palette.toml), dark fill, metal rim;
- **picture** — the AI render in its own colours, cut from its background and scaled
  to fill the frame;
- **colour coding** — the palette that applies (damage type, else harm/heal/help,
  else tradition, else ability type): the picture is gradient-mapped onto its ramp,
  and the frame's inner rim takes its middle colour;
- **badges** — action cost pips top-left, area shape mark or an item's grade stars
  bottom-right, drawn as vectors so they are crisp at any export size.

An item icon (`is_item`) has no frame: the picture stands on a transparent background
so the game can place it on any slot, and its badges carry a dark outline instead of a
plate so they read on whatever is behind them.

Composed at 4x the export size and downscaled once, for clean antialiasing.
"""
from __future__ import annotations

import functools
import io
import json
import math
import tomllib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from abilities import ITEM_KINDS, Ability

HERE = Path(__file__).resolve().parent
PALETTE = tomllib.loads((HERE / "palette.toml").read_text())
# Pictures meant to read as steps of one image (seen, hidden, undetected...): each
# list in concepts_series.json, `{records: {series: [keys]}}`, is painted from one
# seed, so its near-identical concept lines come out as the same composition.
SERIES_FILE = HERE / "concepts_series.json"

BACKGROUND = (16, 16, 22, 255)
RIM = (176, 168, 152, 255)
BADGE = (240, 232, 214, 255)
BADGE_SHADOW = (0, 0, 0, 200)
STAR = (236, 196, 92, 255)
STAR_FACET = (255, 240, 200, 255)


def is_item(ability: Ability) -> bool:
    return ability.kind in ITEM_KINDS


def palette(ability: Ability) -> dict:
    """The first palette that applies, in palette.toml's order: damage type, then
    harm/heal/help, then tradition, then ability type. What it does outranks where it
    comes from: a divine heal takes the healing palette, not the divine one."""
    for table, value in (
        ("damage_type", ability.damage_type),
        # "neutral" names no side palette, so it falls through to the ability type's.
        ("side", ability.side),
        ("tradition", ability.tradition),
        ("ability_type", ability.kind),
    ):
        entry = PALETTE[table].get(value or "")
        if entry:
            return entry
    return PALETTE["ability_type"]["General"]


def look(ability: Ability) -> tuple:
    """Everything an icon is composed from except its grade: records with the same look
    differ only by their grade stars, so one review covers them all. Keep it in step
    with what `compose` reads."""
    return (ability.picture or ability.key, json.dumps(scheme(ability), sort_keys=True),
            ability.bulk, ability.actions, ability.area, ability.kind in ITEM_KINDS)


@functools.lru_cache(maxsize=1)
def _series_steps(stamp: int) -> dict[str, tuple[str, int, int]]:
    data = json.loads(SERIES_FILE.read_text()) if stamp else {}
    return {key: (name, i, len(keys)) for series in data.values() for name, keys in series.items()
            for i, key in enumerate(keys)}


def series_step(key: str) -> tuple[str, int, int] | None:
    """The series `key` is a step of, its place in it and the series' length. Read
    fresh, keyed on the file's mtime: series are edited while builds run."""
    stamp = SERIES_FILE.stat().st_mtime_ns if SERIES_FILE.exists() else 0
    return _series_steps(stamp).get(key)


def scheme(ability: Ability) -> dict:
    """The palette an icon is composed in: `palette`, except along a series that
    palette.toml gives a gradient (`[series.<name>]`), where each step takes its
    share of the way from the `from` ramp to the `to` ramp. The prompt keeps asking
    for `palette`'s words, so a series stays one composition painted from one seed."""
    base = palette(ability)
    step = series_step(ability.key)
    gradient = PALETTE.get("series", {}).get(step[0]) if step else None
    if not gradient:
        return base
    _, i, n = step
    t = i / (n - 1) if n > 1 else 0.0
    ramp = [[round(a + (b - a) * t) for a, b in zip(lo, hi)] for lo, hi in zip(gradient["from"], gradient["to"])]
    return {**base, "ramp": ramp, "blend": gradient.get("blend", base.get("blend", PALETTE["blend"])),
            "frameless": gradient.get("frameless", False)}


def gradient_map(rgb: np.ndarray, ramp: list[list[int]], blend: float) -> np.ndarray:
    """Recolour by brightness: each pixel's luminance picks its colour off the ramp, so
    the picture keeps its shading while every icon in a palette shares one scheme."""
    luminance = (rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)) / 255.0
    stops = np.linspace(0.0, 1.0, len(ramp))
    colours = np.asarray(ramp, dtype=np.float32)
    mapped = np.stack([np.interp(luminance, stops, colours[:, c]) for c in range(3)], axis=-1)
    return mapped * blend + rgb * (1.0 - blend)


def _polygon(sides: int, size: int, inset: float, rotation: float = -math.pi / 2) -> list[tuple[float, float]]:
    c, r = size / 2, size / 2 - inset
    return [(c + r * math.cos(rotation + 2 * math.pi * i / sides), c + r * math.sin(rotation + 2 * math.pi * i / sides))
            for i in range(sides)]


def frame_mask(shape: str, size: int, inset: float) -> Image.Image:
    """A filled mask of the frame shape; every shape name is one palette.toml can use."""
    mask = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(mask)
    box = (inset, inset, size - inset, size - inset)
    if shape == "circle":
        draw.ellipse(box, fill=255)
    elif shape == "rounded":
        draw.rounded_rectangle(box, radius=size * 0.16, fill=255)
    elif shape == "square":
        draw.rectangle(box, fill=255)
    elif shape == "diamond":
        draw.polygon(_polygon(4, size, inset), fill=255)
    elif shape == "hexagon":
        draw.polygon(_polygon(6, size, inset, 0.0), fill=255)
    elif shape == "octagon":
        draw.polygon(_polygon(8, size, inset, math.pi / 8), fill=255)
    elif shape == "shield":
        w, h = size - 2 * inset, size - 2 * inset
        draw.polygon([(inset, inset), (inset + w, inset), (inset + w, inset + h * 0.55),
                      (size / 2, inset + h), (inset, inset + h * 0.55)], fill=255)
    elif shape == "pentagon":
        draw.polygon(_polygon(5, size, inset), fill=255)
    elif shape == "star":
        c = size / 2
        points = []
        for i in range(16):
            r = (size / 2 - inset) * (1.0 if i % 2 == 0 else 0.82)
            a = -math.pi / 2 + math.pi * i / 8
            points.append((c + r * math.cos(a), c + r * math.sin(a)))
        draw.polygon(points, fill=255)
    else:
        raise ValueError(f"unknown frame shape {shape!r}")
    return mask


# A band whose median is no brighter than this is the black backdrop the prompt asks for.
BACKDROP_DARK = 64
# How far in to look for it, as a share of the render's side.
BACKDROP_MAX_INSET = 0.2


def _backdrop(rgb: np.ndarray) -> tuple[np.ndarray, int]:
    """The render's backdrop colour, and how far in from the edge it starts.

    Many renders come back as a tarot card: a light parchment border around the black
    field the prompt asked for. Reading the backdrop off the outermost border takes the
    parchment for it, so the cut keeps the black field and drops the light subject,
    which inverts the picture. So walk inward a band at a time and take the first dark
    band; a render with no dark band within reach has a light backdrop, read off its edge.
    """
    n = rgb.shape[0]
    edge = max(4, n // 25)

    def band(i: int) -> np.ndarray:
        return np.median(np.concatenate([
            rgb[i:i + edge, i:n - i].reshape(-1, 3), rgb[n - i - edge:n - i, i:n - i].reshape(-1, 3),
            rgb[i:n - i, i:i + edge].reshape(-1, 3), rgb[i:n - i, n - i - edge:n - i].reshape(-1, 3),
        ]), axis=0)

    for i in range(0, int(n * BACKDROP_MAX_INSET) + 1, edge):
        colour = band(i)
        if colour.max() <= BACKDROP_DARK:
            return colour, i
    return band(0), 0


def _square(image: Image.Image) -> Image.Image:
    """`image` centred on a square of its own corner colour.

    A render is always square, but a picture edited by hand is whatever the editor
    saved, a crop included, and every step below reads it as an n x n grid."""
    if image.width == image.height:
        return image
    side = max(image.size)
    corners = [image.getpixel(xy) for xy in ((0, 0), (image.width - 1, 0), (0, image.height - 1),
                                             (image.width - 1, image.height - 1))]
    backdrop = tuple(int(np.median([c[i] for c in corners])) for i in range(3))
    canvas = Image.new("RGB", (side, side), backdrop)
    canvas.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
    return canvas


def glyph_layer(render_png: bytes, box: int, ramp: list[list[int]], blend: float,
                solid: bool = False) -> Image.Image:
    """The render's subject, cut from its background, recoloured onto its palette's
    ramp, cropped to its own extent, scaled to fill `box`, with a dark outline.

    The prompt asks for a plain black background, so the subject is whatever differs
    from it; the backdrop colour is read off the render (`_backdrop`) rather than assumed.
    Cropping to the subject's bounding box is what makes it large: the model rarely
    fills its canvas, and placing the whole render left the subject a fraction of the
    icon. Dark strokes inside the subject cut out too, which is invisible: the frame's
    fill behind them is just as dark. With no frame behind it (`solid`), those holes
    would show the background, so every hole enclosed by the subject is filled back in.
    """
    with Image.open(io.BytesIO(render_png)) as image:
        rgb = np.asarray(_square(image.convert("RGB")), dtype=np.float32)
    n = rgb.shape[0]
    background, inset = _backdrop(rgb)
    difference = np.abs(rgb - background).max(axis=2) / 255.0
    alpha = np.clip((difference - 0.08) / 0.2, 0.0, 1.0)
    # Everything outside the backdrop's band is the card's drawn frame, not subject.
    if inset:
        alpha[:inset], alpha[-inset:], alpha[:, :inset], alpha[:, -inset:] = 0, 0, 0, 0
    # Fade the edges out. The distilled models run without CFG, so a negative prompt
    # ("border, frame, text") is ignored and they often draw their own frame or app-icon
    # tile around the subject; this keeps only the centre, where the subject is.
    yy, xx = np.mgrid[0:n, 0:n]
    radius = np.hypot(xx - n / 2, yy - n / 2) / (n / 2)
    alpha *= np.clip((0.92 - radius) / 0.22, 0.0, 1.0)
    if solid:
        alpha = _fill_holes(alpha)

    ys, xs = np.nonzero(alpha > 0.3)
    if len(xs):
        cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
        half = max(xs.max() - xs.min(), ys.max() - ys.min()) / 2 * 1.06
        left, top = int(max(0, cx - half)), int(max(0, cy - half))
        right, bottom = int(min(n, cx + half)), int(min(n, cy + half))
        rgb, alpha = rgb[top:bottom, left:right], alpha[top:bottom, left:right]

    # Cut on the original colours, recolour after: the background is found by how far
    # a pixel is from the render's own backdrop, which the ramp would blur.
    rgb = gradient_map(rgb, ramp, blend)
    rgba = np.dstack([np.clip(rgb, 0, 255), alpha * 255]).astype(np.uint8)
    glyph = Image.fromarray(rgba, "RGBA").resize((box, box), Image.Resampling.LANCZOS)

    spread = max(3, box // 36) | 1  # MaxFilter wants an odd size
    halo = glyph.getchannel("A").filter(ImageFilter.MaxFilter(spread)).filter(ImageFilter.GaussianBlur(spread / 3))
    shadow = Image.new("RGBA", (box, box), (0, 0, 0, 0))
    shadow.paste(Image.new("RGBA", (box, box), (0, 0, 0, 235)), mask=halo)
    return Image.alpha_composite(shadow, glyph)


def _fill_holes(alpha: np.ndarray) -> np.ndarray:
    """`alpha` with every pixel the backdrop cannot reach from the border made opaque:
    the dark strokes and shadows inside the subject, which the cut removed because they
    are as dark as the backdrop."""
    solid = Image.fromarray(((alpha > 0.3) * 255).astype(np.uint8))
    padded = Image.new("L", (solid.width + 2, solid.height + 2), 0)
    padded.paste(solid, (1, 1))
    ImageDraw.floodfill(padded, (0, 0), 128)
    outside = np.asarray(padded)[1:-1, 1:-1] == 128
    return np.where(outside, alpha, 1.0)


def outlined(layer: Image.Image) -> Image.Image:
    """`layer` over a dark halo of its own shape, so a badge drawn without a plate still
    reads over a light background."""
    spread = max(3, layer.width // 48) | 1
    halo = layer.getchannel("A").filter(ImageFilter.MaxFilter(spread)).filter(ImageFilter.GaussianBlur(spread / 3))
    shadow = Image.new("RGBA", layer.size, (0, 0, 0, 0))
    shadow.paste(Image.new("RGBA", layer.size, (0, 0, 0, 240)), mask=halo)
    return Image.alpha_composite(shadow, layer)


def fill(size: int, mask: Image.Image) -> Image.Image:
    """The frame's fill: flat and as dark as the renders' own black backdrop.

    Don't light it in the ability's colour. The cut makes every shadow inside the
    subject transparent too, since a shadow is as dark as the backdrop, so a lit fill
    shows through the figure as a spotlight; filling those shadows in instead leaves
    them as black blobs against the lit fill, a halo. Only a fill that matches the
    backdrop hides both. The type coding is carried by the rim's inner band.
    """
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    canvas.paste(Image.new("RGBA", (size, size), BACKGROUND), mask=mask)
    return canvas


def _diamond(draw: ImageDraw.ImageDraw, cx: float, cy: float, r: float, filled: bool, width: int) -> None:
    points = [(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)]
    draw.polygon([(x + width / 2, y + width / 2) for x, y in points], fill=BADGE_SHADOW)
    draw.polygon(points, fill=BADGE if filled else None, outline=BADGE, width=width)


def draw_badges(canvas: Image.Image, ability: Ability, plated: bool = True) -> None:
    """Action cost top-left and area shape bottom-right. `plated` puts a dark plate
    behind each group, so it reads over the rim and the glyph; an unframed item icon is
    drawn without one and outlined (`outlined`) instead."""
    size = canvas.width
    draw = ImageDraw.Draw(canvas)
    r, w = size * 0.055, max(2, size // 64)
    corner = 0.2 if plated else 0.1
    x0, y0 = size * corner, size * corner
    ax, ay = size * 0.8, size * 0.8
    plate = (8, 8, 12, 215)
    pips = int(ability.actions) if ability.actions in ("1", "2", "3") else (1 if ability.actions != "passive" else 0)
    if pips and plated:
        draw.rounded_rectangle((x0 - r * 1.6, y0 - r * 1.6, x0 + r * (2.1 * (pips - 1) + 1.6), y0 + r * 1.6),
                               radius=r, fill=plate)
    if ability.area and plated:
        draw.ellipse((ax - r * 1.9, ay - r * 1.9, ax + r * 1.9, ay + r * 1.9), fill=plate)
    if ability.actions in ("1", "2", "3"):
        for i in range(int(ability.actions)):
            _diamond(draw, x0 + i * r * 2.1, y0, r, True, w)
    elif ability.actions == "free":
        _diamond(draw, x0, y0, r, False, w)
    elif ability.actions == "reaction":
        box = (x0 - r, y0 - r, x0 + r, y0 + r)
        draw.arc(box, 200, 520, fill=BADGE, width=w * 2)
        draw.polygon([(x0 + r * 0.2, y0 - r * 1.35), (x0 + r * 0.95, y0 - r * 0.95), (x0 + r * 0.25, y0 - r * 0.45)], fill=BADGE)
    elif ability.actions == "long":
        draw.polygon([(x0 - r, y0 - r), (x0 + r, y0 - r), (x0, y0)], fill=BADGE)
        draw.polygon([(x0 - r, y0 + r), (x0 + r, y0 + r), (x0, y0)], fill=BADGE)

    if ability.area == "Burst" or ability.area == "Ring":
        draw.ellipse((ax - r, ay - r, ax + r, ay + r), outline=BADGE, width=w * 2)
        if ability.area == "Burst":
            draw.ellipse((ax - r * 0.35, ay - r * 0.35, ax + r * 0.35, ay + r * 0.35), fill=BADGE)
    elif ability.area == "Cone":
        draw.pieslice((ax - r * 1.6, ay - r * 1.6, ax + r * 1.6, ay + r * 1.6), 200, 250, fill=BADGE)
    elif ability.area == "Line":
        draw.line((ax - r * 1.2, ay + r * 1.2, ax + r * 1.2, ay - r * 1.2), fill=BADGE, width=w * 3)


def _star(cx: float, cy: float, r: float) -> list[tuple[float, float]]:
    return [(cx + (r if i % 2 == 0 else r * 0.45) * math.cos(-math.pi / 2 + i * math.pi / 5),
             cy + (r if i % 2 == 0 else r * 0.45) * math.sin(-math.pi / 2 + i * math.pi / 5))
            for i in range(10)]


def draw_grade(canvas: Image.Image, grade: int) -> None:
    """An item's grade as that many stars in a row from the bottom-right corner: a
    lesser item shows the same two stars in any family, and more stars read as better
    without knowing whether greater outranks major. Only the earned stars are drawn, so
    the row stays short and clear of the picture."""
    size = canvas.width
    draw = ImageDraw.Draw(canvas)
    r = size * 0.055
    for i in range(grade):
        cx, cy = size * 0.92 - i * r * 2.15, size * 0.92
        draw.polygon(_star(cx, cy, r), fill=STAR)
        draw.polygon(_star(cx - r * 0.08, cy - r * 0.1, r * 0.35), fill=STAR_FACET)


def compose(ability: Ability, render_png: bytes, export_size: int) -> Image.Image:
    size = export_size * 4
    inset = size * 0.02
    shape = PALETTE["frame"].get(ability.kind, "rounded")
    mask = frame_mask(shape, size, inset)
    colours = scheme(ability)
    colour = tuple(colours["ramp"][len(colours["ramp"]) // 2])

    if is_item(ability) or colours.get("frameless"):
        return compose_bare(ability, render_png, export_size, colours)

    canvas = fill(size, mask)

    glyph_size = int(size * 0.84)
    glyph = glyph_layer(render_png, glyph_size, colours["ramp"], colours.get("blend", PALETTE["blend"]))
    layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    offset = (size - glyph_size) // 2
    layer.paste(glyph, (offset, offset))
    clipped = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    clipped.paste(layer, mask=Image.fromarray(np.minimum(np.asarray(layer)[..., 3], np.asarray(mask)), "L"))
    canvas = Image.alpha_composite(canvas, clipped)

    canvas = Image.alpha_composite(canvas, rim(shape, size, inset, colour))

    draw_badges(canvas, ability)
    return canvas.resize((export_size, export_size), Image.Resampling.LANCZOS)


# How large an item's picture looks, by its Bulk: negligible, light, 1, 2, 3+. Steps
# rather than a formula, since Bulk is a coarse ladder and each rung should read as
# its own size beside the others. Without them every picture, cropped to its subject,
# filled the icon alike and a compass looked as large as half plate.
ITEM_SIZE = ((0.0, 0.385), (0.1, 0.48), (1.0, 0.585), (2.0, 0.66), (3.0, 0.71))
# The picture's longest side never exceeds this fraction of the icon.
ITEM_MAX = 0.92
# How much a picture's shape counts toward how large it looks. A picture's longest
# side alone (0) makes a spear as slight as a ring, since it covers a sliver of its
# square; its area alone (0.5) blows a ring up to a spear's length. Between the two,
# a long thin item is drawn longer than a compact one of the same Bulk.
SHAPE_WEIGHT = 0.25


def item_size(bulk: float | None) -> float:
    """How large an item of `bulk` looks, as the side of the icon a picture that fills
    its square would take. A record stating no Bulk (a scroll, a wand) is light."""
    bulk = 0.1 if bulk is None else bulk
    return max(size for floor, size in ITEM_SIZE if bulk >= floor)


def compose_bare(ability: Ability, render_png: bytes, export_size: int, colours: dict) -> Image.Image:
    """An icon with no frame: the picture alone on a transparent background, holes
    filled, with its action cost and grade drawn as outlined badges over it. Items, and
    a series whose gradient asks for it (an overlay over a token or portrait). An item
    is sized by its Bulk and shape (`ITEM_SIZE`, `SHAPE_WEIGHT`); anything else fills
    the icon."""
    size = export_size * 4
    largest = int(size * ITEM_MAX)
    glyph = glyph_layer(render_png, largest, colours["ramp"], colours.get("blend", PALETTE["blend"]), solid=True)
    glyph_size = largest
    if is_item(ability):
        coverage = max(float((np.asarray(glyph.getchannel("A")) > 128).mean()), 0.01)
        glyph_size = min(largest, int(size * item_size(ability.bulk) / coverage ** SHAPE_WEIGHT))
        glyph = glyph.resize((glyph_size, glyph_size), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    offset = (size - glyph_size) // 2
    canvas.alpha_composite(glyph, (offset, offset))

    badges = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw_badges(badges, ability, plated=False)
    if ability.grade:
        draw_grade(badges, ability.grade)
    canvas = Image.alpha_composite(canvas, outlined(badges))
    return canvas.resize((export_size, export_size), Image.Resampling.LANCZOS)


def rim(shape: str, size: int, inset: float, colour: tuple[int, int, int]) -> Image.Image:
    """The frame outline in metal, then an inner band in `colour`."""
    rim_width = max(4, size // 40)
    outline = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    edge = np.asarray(frame_mask(shape, size, inset), dtype=np.int16)
    inner = np.asarray(frame_mask(shape, size, inset + rim_width), dtype=np.int16)
    ring = np.clip(edge - inner, 0, 255).astype(np.uint8)
    outline.paste(Image.new("RGBA", (size, size), RIM), mask=Image.fromarray(ring, "L"))
    inner_ring = np.clip(inner - np.asarray(frame_mask(shape, size, inset + rim_width * 2), dtype=np.int16), 0, 255)
    outline.paste(Image.new("RGBA", (size, size), (*colour, 230)), mask=Image.fromarray(inner_ring.astype(np.uint8), "L"))
    return outline


# Tarnished gold, the accent the style prompt asks for.
PORTRAIT_RIM = (160, 137, 79)
# One warm sepia-to-bone grade over every portrait, lightly: it puts each render in the
# icons' tonal key whatever palette the model chose. Past about 0.3 it washes out the
# skin colours that tell ancestries apart.
PORTRAIT_GRADE = [[14, 11, 10], [66, 52, 40], [146, 120, 84], [206, 186, 140], [238, 228, 205]]
PORTRAIT_GRADE_BLEND = 0.25


def compose_portrait(render_png: bytes, export_size: int) -> Image.Image:
    """A portrait: the render in its own colours under a light shared grade, centre-cropped
    square, its edges darkened into the frame, inside a rounded frame with the icons' rim.

    No full gradient map, unlike an icon: a face mapped onto a five-stop ramp goes flat and
    waxy, and a portrait carries no palette coding to show. No crop to the subject
    either: a bust already fills the render, and cropping to its extent would cut the
    shoulders unevenly. The vignette does what the icons' edge fade does, hiding any
    border the model drew, since the negative prompt is inert at these settings.
    """
    size = export_size * 4
    inset = size * 0.02
    mask = frame_mask("rounded", size, inset)
    with Image.open(io.BytesIO(render_png)) as image:
        picture = ImageOps.fit(image.convert("RGB"), (size, size), Image.Resampling.LANCZOS)
    rgb = gradient_map(np.asarray(picture, dtype=np.float32), PORTRAIT_GRADE, PORTRAIT_GRADE_BLEND)
    yy, xx = np.mgrid[0:size, 0:size]
    radius = np.hypot(xx - size / 2, yy - size / 2) / (size / 2)
    keep = np.clip((1.2 - radius) / 0.45, 0.0, 1.0)[..., None]
    rgb = rgb * keep + np.asarray(BACKGROUND[:3], dtype=np.float32) * (1.0 - keep)
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    canvas.paste(Image.fromarray(rgb.astype(np.uint8), "RGB"), mask=mask)
    canvas = Image.alpha_composite(canvas, rim("rounded", size, inset, PORTRAIT_RIM))
    return canvas.resize((export_size, export_size), Image.Resampling.LANCZOS)
