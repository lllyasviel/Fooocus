"""Things that sit on top of a picture (texts, images, shapes), and frames, collages and fonts.

The photo editor, the design templates and the story pages all draw with this, so a dragged layer looks the same
in the preview and in the saved file. All sizes and positions are percentages of the picture.
"""
import hashlib
import importlib.util
import json
import math
import os
import re

import numpy as np
import requests
from PIL import Image, ImageColor, ImageDraw, ImageFilter, ImageFont, ImageOps

import modules.config

MAX_LAYERS = 40
KINDS = ('text', 'image', 'shape')
ALIGN = ('left', 'center', 'right')
SHAPES = ['Rectangle', 'Circle', 'Line', 'Arrow', 'Star', 'Badge', 'Heart', 'Speech bubble', 'Ribbon', 'Tick']
FRAMES = ['None', 'Border', 'Polaroid', 'Film', 'Rounded', 'Shadow', 'Double line']
COLLAGES = ['Grid', 'Big left', 'Big top', 'Side by side', 'Stacked']
POSITIONS = {'Top left': (0, 0), 'Top': (1, 0), 'Top right': (2, 0), 'Left': (0, 1), 'Centre': (1, 1), 'Right': (2, 1),
             'Bottom left': (0, 2), 'Bottom': (1, 2), 'Bottom right': (2, 2)}

# every value a layer can have, with its default and, for numbers, its limits
FIELDS = {
    'x': (50, -20, 120), 'y': (50, -20, 120), 'angle': (0, -180, 180), 'opacity': (100, 0, 100),
    'size': (30, 1, 200),  # text: height of a line, others: width
    'stretch': (100, 5, 400),  # shapes: height compared to the normal height
    'width': (90, 10, 100),  # text: where lines wrap
    'corner': (0, 0, 50),  # boxes: roundness
}

# Open fonts from Google Fonts, fetched the first time they are used. DejaVu comes with matplotlib and always works.
_FONTS_URL = 'https://raw.githubusercontent.com/google/fonts/main/'
FONTS = {
    'Poppins': ('ofl/poppins/Poppins-Bold.ttf', 'DejaVuSans-Bold.ttf'),
    'Poppins light': ('ofl/poppins/Poppins-Regular.ttf', 'DejaVuSans.ttf'),
    'Anton': ('ofl/anton/Anton-Regular.ttf', 'DejaVuSansCondensed-Bold.ttf'),
    'Bebas': ('ofl/bebasneue/BebasNeue-Regular.ttf', 'DejaVuSansCondensed-Bold.ttf'),
    'Abril': ('ofl/abrilfatface/AbrilFatface-Regular.ttf', 'DejaVuSerif-Bold.ttf'),
    'Serif': ('ofl/dmserifdisplay/DMSerifDisplay-Regular.ttf', 'DejaVuSerif.ttf'),
    'Lobster': ('ofl/lobster/Lobster-Regular.ttf', 'DejaVuSerif-BoldItalic.ttf'),
    'Pacifico': ('ofl/pacifico/Pacifico-Regular.ttf', 'DejaVuSerif-Italic.ttf'),
    'Comic': ('ofl/bangers/Bangers-Regular.ttf', 'DejaVuSans-Bold.ttf'),
    'Marker': ('apache/permanentmarker/PermanentMarker-Regular.ttf', 'DejaVuSans-Oblique.ttf'),
}
_unavailable_fonts = set()


def _font_path(name: str) -> str | None:
    remote, fallback = FONTS.get(name, FONTS['Poppins'])
    path = os.path.join(os.path.dirname(modules.config.path_vae_approx), 'fonts', os.path.basename(remote))
    if not os.path.exists(path) and remote not in _unavailable_fonts:
        from modules.model_links import LinkError, download
        try:
            download(_FONTS_URL + remote, path)
        except LinkError as e:
            offline = isinstance(e.__context__, requests.RequestException)
            _unavailable_fonts.update([x for x, _ in FONTS.values()] if offline else [remote])  # ask once, not for every preview
            print(f'[Fonts] {name} is not available, using a built-in font. {e}')
    if os.path.exists(path):
        return path
    matplotlib = importlib.util.find_spec('matplotlib')
    path = matplotlib and os.path.join(os.path.dirname(matplotlib.origin), 'mpl-data', 'fonts', 'ttf', fallback)
    return path if path and os.path.exists(path) else None


def font(name: str, size: int):
    path = _font_path(name)
    return ImageFont.truetype(path, size) if path else ImageFont.load_default(size)


def parse_color(value) -> tuple[int, int, int]:
    """Browsers send '#rrggbb' or 'rgb(…)'. Anything unreadable becomes white."""
    try:
        return ImageColor.getrgb(value or '')[:3]
    except (ValueError, AttributeError, TypeError):
        return 255, 255, 255


def is_light(color) -> bool:
    return float(np.dot(color, (0.299, 0.587, 0.114))) > 128


# ---------- layers ----------

def _number(value, default, low, high) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    return min(max(value, low), high) if math.isfinite(value) else default


def _one_of(value, choices, default: str) -> str:
    return value if isinstance(value, str) and value in choices else default


def clean_layer(raw: dict) -> dict:
    """The page sends layers as text, so every value is checked before it is used."""
    layer = {key: _number(raw.get(key), *limits) for key, limits in FIELDS.items()}
    layer['id'] = re.sub(r'\W', '', str(raw.get('id', '')))[:16] or os.urandom(4).hex()
    layer['kind'] = _one_of(raw.get('kind'), KINDS, 'text')
    layer['text'] = str(raw.get('text') or '')[:600]
    layer['font'] = _one_of(raw.get('font'), FONTS, 'Poppins')
    layer['align'] = _one_of(raw.get('align'), ALIGN, 'center')
    layer['shape'] = _one_of(raw.get('shape'), SHAPES, SHAPES[0])
    layer['color'] = '#%02x%02x%02x' % parse_color(raw.get('color'))
    layer['back'] = '#%02x%02x%02x' % parse_color(raw['back']) if raw.get('back') else ''
    layer['outline'], layer['shadow'] = bool(raw.get('outline')), bool(raw.get('shadow'))
    src = str(raw.get('src') or '')
    layer['src'] = src if re.fullmatch(r'[0-9a-f]{24}\.png', src) else ''
    return layer


def parse_layers(text) -> list[dict]:
    try:
        raw = json.loads(text or '[]') if not isinstance(text, list) else text
    except (ValueError, TypeError, RecursionError):
        return []
    if not isinstance(raw, list):
        return []
    return [clean_layer(layer) for layer in raw[:MAX_LAYERS] if isinstance(layer, dict)]


def _layer_file(name: str) -> str:
    return os.path.join(modules.config.path_outputs, 'studio', 'layers', name)


def store_image(image: Image.Image) -> str:
    """Keeps an added picture next to the outputs, so layers only need to carry its name."""
    image = image.convert('RGBA')
    image.thumbnail((2048, 2048))
    name = hashlib.sha256(image.tobytes() + str(image.size).encode()).hexdigest()[:24] + '.png'
    if not os.path.exists(_layer_file(name)):
        os.makedirs(os.path.dirname(_layer_file(name)), exist_ok=True)
        image.save(_layer_file(name))
    return name


def _wrap(text: str, fits) -> str:
    lines = []
    for paragraph in text.splitlines():
        line = ''
        for word in paragraph.split():
            if line and not fits(f'{line} {word}'):
                lines.append(line)
                line = word
            else:
                line = f'{line} {word}'.strip()
        lines.append(line)
    return '\n'.join(lines)


def _text_sprite(s: dict, width: int, height: int) -> Image.Image:
    size, limit = max(4, round(height * s['size'] / 100)), max(8, width * s['width'] / 100)
    draw = ImageDraw.Draw(Image.new('RGBA', (1, 1)))
    for _ in range(3):  # a word longer than the line makes the text smaller instead of running out of the picture
        face, stroke = font(s['font'], size), size // 14 if s['outline'] else 0
        text = _wrap(s['text'].strip(), lambda line: draw.textlength(line, font=face) + 2 * stroke <= limit)
        box = draw.multiline_textbbox((0, 0), text, font=face, stroke_width=stroke, align=s['align'], spacing=size * 0.2)
        if box[2] - box[0] <= limit + 1 or size <= 4:
            break
        size = max(4, int(size * limit / (box[2] - box[0])))
    pad = max(1, round(size * (0.35 if s['back'] else 0.25 if s['shadow'] else 0.02)))
    sprite = Image.new('RGBA', (math.ceil(box[2] - box[0]) + 2 * pad, math.ceil(box[3] - box[1]) + 2 * pad))
    color = parse_color(s['color'])
    if s['back']:
        radius = min(sprite.size) * s['corner'] / 100
        ImageDraw.Draw(sprite).rounded_rectangle((0, 0, sprite.width - 1, sprite.height - 1), radius, fill=parse_color(s['back']) + (255,))
    at = (pad - box[0], pad - box[1])
    options = dict(font=face, stroke_width=stroke, align=s['align'], spacing=size * 0.2)
    if s['shadow']:
        shade = Image.new('RGBA', sprite.size)
        ImageDraw.Draw(shade).multiline_text((at[0], at[1] + size * 0.05), text, fill=(0, 0, 0, 190), **options)
        sprite.alpha_composite(shade.filter(ImageFilter.GaussianBlur(max(1, size * 0.07))))
    ink = Image.new('RGBA', sprite.size)
    ImageDraw.Draw(ink).multiline_text(at, text, fill=color + (255,), stroke_fill=(0, 0, 0, 255) if is_light(color) else (255, 255, 255, 255), **options)
    sprite.alpha_composite(ink)
    return sprite


def _star(points: int, inner: float) -> list[tuple[float, float]]:
    corners = []
    for i in range(points * 2):
        radius, angle = (0.5 if i % 2 == 0 else 0.5 * inner), math.pi * i / points - math.pi / 2
        corners.append((0.5 + radius * math.cos(angle), 0.5 + radius * math.sin(angle)))
    return corners


def _heart() -> list[tuple[float, float]]:
    corners = []
    for i in range(80):
        t = 2 * math.pi * i / 80
        x, y = 16 * math.sin(t) ** 3, 13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t)
        corners.append((0.5 + x / 34, 0.46 - y / 34))
    return corners


# height compared to the width, before stretching
_SHAPE_HEIGHT = {'Rectangle': 0.6, 'Line': 0.03, 'Arrow': 0.4, 'Speech bubble': 0.7, 'Ribbon': 0.28, 'Tick': 0.8}


def _shape_sprite(s: dict, width: int, height: int) -> Image.Image:
    w = max(2, round(width * s['size'] / 100))
    h = min(max(2, round(w * _SHAPE_HEIGHT.get(s['shape'], 1.0) * s['stretch'] / 100)), 4 * max(width, height))
    scale = 3 if max(w, h) < 1400 else 1  # drawn larger and shrunk, so edges are smooth
    W, H = w * scale, h * scale
    mask = Image.new('L', (W, H))
    draw, shape = ImageDraw.Draw(mask), s['shape']
    polygon = lambda corners: draw.polygon([(x * (W - 1), y * (H - 1)) for x, y in corners], fill=255)
    if shape in ('Rectangle', 'Line'):
        draw.rounded_rectangle((0, 0, W - 1, H - 1), min(W, H) * s['corner'] / 100, fill=255)
    elif shape == 'Circle':
        draw.ellipse((0, 0, W - 1, H - 1), fill=255)
    elif shape == 'Arrow':
        polygon([(0, 0.3), (0.62, 0.3), (0.62, 0), (1, 0.5), (0.62, 1), (0.62, 0.7), (0, 0.7)])
    elif shape == 'Star':
        polygon(_star(5, 0.45))
    elif shape == 'Badge':
        polygon(_star(18, 0.86))
    elif shape == 'Heart':
        polygon(_heart())
    elif shape == 'Speech bubble':
        draw.rounded_rectangle((0, 0, W - 1, H * 0.8), H * 0.3, fill=255)
        polygon([(0.2, 0.7), (0.42, 0.7), (0.16, 1)])
    elif shape == 'Ribbon':
        polygon([(0, 0), (1, 0), (0.93, 0.5), (1, 1), (0, 1), (0.07, 0.5)])
    elif shape == 'Tick':
        polygon([(0, 0.55), (0.14, 0.38), (0.36, 0.64), (0.85, 0), (1, 0.14), (0.37, 1)])
    sprite = Image.new('RGBA', (w, h), parse_color(s['color']))
    sprite.putalpha(mask.resize((w, h), Image.Resampling.LANCZOS))
    return sprite


def sprite(layer: dict, width: int, height: int) -> Image.Image | None:
    """The layer by itself, not turned and not faded. None when there is nothing to draw."""
    if layer['kind'] == 'text':
        return _text_sprite(layer, width, height) if layer['text'].strip() else None
    if layer['kind'] == 'shape':
        return _shape_sprite(layer, width, height)
    if not layer['src'] or not os.path.exists(_layer_file(layer['src'])):
        return None
    with Image.open(_layer_file(layer['src'])) as image:
        image = image.convert('RGBA')
    w = max(1, round(width * layer['size'] / 100))
    return image.resize((w, max(1, round(image.height * w / image.width))), Image.Resampling.LANCZOS)


def draw_layers(image: Image.Image, layers) -> Image.Image:
    """Returns the picture with all layers on it, the first one at the bottom."""
    layers = parse_layers(layers)
    if not layers:
        return image
    result = image.convert('RGBA')
    for layer in layers:
        part = sprite(layer, *image.size)
        if part is None or not layer['opacity']:
            continue
        if layer['opacity'] < 100:
            part.putalpha(part.getchannel('A').point(lambda a: round(a * layer['opacity'] / 100)))
        if layer['angle']:
            part = part.rotate(-layer['angle'], Image.Resampling.BICUBIC, expand=True)
        at = round(image.width * layer['x'] / 100 - part.width / 2), round(image.height * layer['y'] / 100 - part.height / 2)
        sheet = Image.new('RGBA', image.size)
        sheet.paste(part, at)
        result.alpha_composite(sheet)
    return result.convert('RGB')


def place_layer(layer: dict, position: str, width: int, height: int) -> dict:
    """Moves a layer to one of the nine positions, a little away from the edge."""
    part = sprite(layer, width, height)
    if part is None or position not in POSITIONS:
        return layer
    column, row = POSITIONS[position]
    margin = min(width, height) * 0.04
    ends = lambda length, own: (margin + own / 2, length / 2, length - margin - own / 2)
    return layer | {'x': ends(width, part.width)[column] / width * 100, 'y': ends(height, part.height)[row] / height * 100}


# ---------- frames and collages ----------

def add_frame(image: Image.Image, name: str, size: float = 5, color: str = '#ffffff') -> Image.Image:
    if name not in FRAMES or name == 'None':
        return image
    unit, color = max(1, round(min(image.size) * _number(size, 5, 0, 30) / 100)), parse_color(color)
    if name == 'Border':
        return ImageOps.expand(image, unit, color)
    if name == 'Polaroid':
        sheet = Image.new('RGB', (image.width + 2 * unit, image.height + 5 * unit), color)
        sheet.paste(image, (unit, unit))
        return sheet
    if name == 'Double line':
        thin = max(1, unit // 6)
        inner = ImageOps.expand(ImageOps.expand(image, unit - thin, color), thin, (0, 0, 0) if is_light(color) else (255, 255, 255))
        return ImageOps.expand(inner, unit // 2 + 1, color)
    if name == 'Film':
        # a strip of film: holes along both long sides
        hole, landscape = unit * 2, image.width >= image.height
        sheet = Image.new('RGB', (image.width + (0 if landscape else 2 * hole), image.height + (2 * hole if landscape else 0)), '#0b0b0c')
        sheet.paste(image, (0, hole) if landscape else (hole, 0))
        draw = ImageDraw.Draw(sheet)
        length, across = (sheet.width, sheet.height) if landscape else (sheet.height, sheet.width)
        count = max(4, round(length / (hole * 1.1)))
        for i in range(count):
            start, wide, tall = (i + 0.25) * length / count, length / count * 0.5, hole * 0.5
            for edge in (hole * 0.25, across - hole * 0.75):
                box = (start, edge, start + wide, edge + tall) if landscape else (edge, start, edge + tall, start + wide)
                draw.rounded_rectangle(box, tall * 0.25, fill='#e8e6e1')
        return sheet
    radius = round(min(image.size) * 0.06)
    mask = Image.new('L', image.size)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, image.width - 1, image.height - 1), radius, fill=255)
    sheet = Image.new('RGB', (image.width + 2 * unit, image.height + 2 * unit), color)
    if name == 'Shadow':
        shade = Image.new('L', sheet.size)
        shade.paste(mask.point(lambda a: a * 0.45), (unit, unit + unit // 3))
        sheet.paste((0, 0, 0), (0, 0), shade.filter(ImageFilter.GaussianBlur(max(1, unit / 2.5))))
    sheet.paste(image, (unit, unit), mask)
    return sheet


def rows_of(count: int, per_row: int) -> list[int]:
    """Spreads pictures over rows as evenly as possible, wider rows last: 5 in rows of 2 -> [1, 2, 2]."""
    rows = -(-count // per_row)
    return [count // rows + (i >= rows - count % rows) for i in range(rows)]


def row_cells(rows: list[int]) -> list[tuple[float, float, float, float]]:
    return [(i / n, r / len(rows), (i + 1) / n, (r + 1) / len(rows)) for r, n in enumerate(rows) for i in range(n)]


def collage_cells(count: int, layout: str) -> list[tuple[float, float, float, float]]:
    """Left, top, right and bottom of every picture, as parts of the whole."""
    rest = count - 1
    if layout == 'Big left' and rest:
        return [(0, 0, 0.62, 1)] + [(0.62, i / rest, 1, (i + 1) / rest) for i in range(rest)]
    if layout == 'Big top' and rest:
        return [(0, 0, 1, 0.62)] + [(i / rest, 0.62, (i + 1) / rest, 1) for i in range(rest)]
    if layout == 'Side by side':
        return row_cells([count])
    if layout == 'Stacked':
        return row_cells([1] * count)
    return row_cells(rows_of(count, math.ceil(math.sqrt(count))))


def fill_cells(size: tuple[int, int], images: list[Image.Image], cells, gap: int = 0, corner: float = 0, background: str = '#ffffff',
               outline: int = 0) -> Image.Image:
    """Puts each picture into its cell, cut to fit. `gap` is the space between and around them in pixels."""
    sheet = Image.new('RGB', size, parse_color(background))
    draw = ImageDraw.Draw(sheet)
    gap = max(0, min(int(gap), min(size) // 6))
    width, height = size[0] - gap, size[1] - gap
    for image, (left, top, right, bottom) in zip(images, cells):
        box = [round(left * width) + gap, round(top * height) + gap, round(right * width), round(bottom * height)]
        w, h = max(1, box[2] - box[0]), max(1, box[3] - box[1])
        # faces are usually in the upper half, so cut more from the bottom
        part = ImageOps.fit(image.convert('RGB'), (w, h), Image.Resampling.LANCZOS, centering=(0.5, 0.4))
        mask = Image.new('L', (w, h))
        ImageDraw.Draw(mask).rounded_rectangle((0, 0, w - 1, h - 1), min(w, h) * _number(corner, 0, 0, 50) / 100, fill=255)
        sheet.paste(part, (box[0], box[1]), mask)
        if outline:
            draw.rectangle((box[0], box[1], box[0] + w - 1, box[1] + h - 1), outline='#111111', width=outline)
    return sheet


def collage(images: list[Image.Image], layout: str, ratio: float = 1.0, gap: float = 2, corner: float = 0, background: str = '#ffffff',
            longest: int = 2048) -> Image.Image:
    size = (longest, max(1, round(longest / ratio))) if ratio >= 1 else (max(1, round(longest * ratio)), longest)
    return fill_cells(size, images, collage_cells(len(images), layout), round(min(size) * _number(gap, 2, 0, 15) / 100), corner, background)


def labelled_grid(images: list[Image.Image], columns: list[str], rows: list[str], cell: int = 512) -> Image.Image:
    """A table of pictures, row by row, with a name above every column and in front of every row."""
    face = font('Poppins light', cell // 18)
    measure = ImageDraw.Draw(Image.new('L', (1, 1)))
    names = [_wrap(name, lambda line: measure.textlength(line, font=face) <= cell * 0.45) for name in rows]
    gap, head = cell // 32, cell // 6
    left = round(max((measure.multiline_textbbox((0, 0), name, font=face)[2] for name in names if name), default=0)) + 2 * gap if any(names) else gap
    height = max(round(cell * image.height / image.width) for image in images)
    sheet = Image.new('RGB', (left + len(columns) * (cell + gap), head + len(rows) * (height + gap)), '#141415')
    draw = ImageDraw.Draw(sheet)
    for c, name in enumerate(columns):
        text = _wrap(name, lambda line: measure.textlength(line, font=face) <= cell)
        draw.multiline_text((left + c * (cell + gap) + cell / 2, head / 2), text, font=face, fill='#ededed', anchor='mm', align='center')
    for r, name in enumerate(names):
        draw.multiline_text((gap, head + r * (height + gap) + height / 2), name, font=face, fill='#ededed', anchor='lm')
    for i, image in enumerate(images):
        part = ImageOps.contain(image.convert('RGB'), (cell, height))
        r, c = divmod(i, len(columns))
        sheet.paste(part, (left + c * (cell + gap) + (cell - part.width) // 2, head + r * (height + gap) + (height - part.height) // 2))
    return sheet


def tiled(image: Image.Image, times: int = 2) -> Image.Image:
    sheet = Image.new('RGB', (image.width * times, image.height * times))
    for i in range(times * times):
        sheet.paste(image, (i % times * image.width, i // times * image.height))
    return sheet


def seam_strength(image: Image.Image) -> float:
    """How visible the edges are when the picture is repeated: about 1 means as smooth as the inside of the picture."""
    x = np.asarray(image.convert('L'), dtype=np.float32)
    inside = np.abs(np.diff(x, axis=0)).mean() + np.abs(np.diff(x, axis=1)).mean()
    edges = np.abs(x[0] - x[-1]).mean() + np.abs(x[:, 0] - x[:, -1]).mean()
    return float(edges / max(inside, 1e-3))
