"""The common look of the review pages of both octopuses: colors, fonts, headings, dashed lines and saving.

The render_review.py of Keuppia levante and that of Nanaimoteuthis haggarti draw their figures with it.
"""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PAGE, PLATE, INK, MUTED, RULE, ACCENT = "#f6f5ec", (234, 236, 224), "#14261b", "#494f44", "#b5bab4", "#19503e"
EVIDENCE = "#0b6fa4"
#: Every photograph is rendered at this multiple of its size and averaged, so that suckers and cirri stay clean.
OVERSAMPLE = 3


def font(size, style="Regular", family="LiberationSans"):
    for name in (f"{family}-{style}.ttf", "DejaVuSans-Bold.ttf" if style == "Bold" else "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def page(size, title, note):
    """An empty sheet with its heading."""
    sheet = Image.new("RGB", size, PAGE)
    draw = ImageDraw.Draw(sheet)
    draw.text((46, 24), title, font=font(47, "Bold"), fill=INK)
    draw.text((size[0] - 46, 48), note, font=font(20), fill=MUTED, anchor="ra")
    draw.line((46, 96, size[0] - 46, 96), fill=RULE)
    return sheet, draw


def strokes(line, broken, dash):
    """A line in one piece, or cut into dashes of the length *dash*. Each piece is a short line again."""
    if not broken:
        return [line]
    along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
    starts = np.arange(0, along[-1], 1.6 * dash)
    places = [np.linspace(start, min(start + dash, along[-1]), 9) for start in starts]
    return [np.column_stack([np.interp(place, along, axis) for axis in line.T]) for place in places]


def publish(picture, destination, *bodies, stage=None):
    """Draw beside the published file and replace it at the end, so an interrupted run leaves it whole."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=stage or destination.parent) as temp:
        picture(Path(temp) / destination.name, *bodies)
        (Path(temp) / destination.name).replace(destination)
    print(f"{destination} {destination.stat().st_size:,} bytes")
