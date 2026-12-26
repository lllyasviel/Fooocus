"""Ready-made work on the Make page: designs with text, product photos, and tests that compare settings.

Every maker turns its form into the values that differ from the normal settings, one dictionary per run.
"""
import html
import json
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

import modules.config
import modules.flags as flags
from modules import layers
from modules.studio import SIZE_PRESETS, LOOKS, MAX_JOBS, StudioError, _data_uri, look_styles

# ---------- designs ----------

_NO_TEXT = 'text, letters, words, watermark, signature'  # the words are drawn on top, so the model must not invent its own


def _text(field: str, y: float, size: float, font: str = 'Poppins', x: float = 50, **more) -> dict:
    return dict(kind='text', text='{' + field + '}', x=x, y=y, size=size, font=font, color='#ffffff') | more


def _shape(shape: str, x: float, y: float, size: float, color: str, **more) -> dict:
    return dict(kind='shape', shape=shape, x=x, y=y, size=size, color=color) | more


# size: exact pixels of the finished design. shape: a name from SIZE_PRESETS. scene: added to what the user asks for.
# needs: a shape is only drawn together with one of these words.
TEMPLATES = {
    'YouTube thumbnail': dict(size=(1280, 720), shape='Wide 16:9', look='Cinematic', scene='on the right side, empty dark space on the left, vivid colours', layers=[
        _text('title', 42, 20, 'Anton', 30, width=54, align='left', outline=True, shadow=True), _text('line', 82, 7, 'Poppins', 25, width=44, back='#e5261f', corner=12)]),
    'Instagram post': dict(size=(1080, 1350), shape='Post 4:5', look='Photo', scene='centred, soft light, space at the top', layers=[
        _text('title', 13, 9, 'Abril', shadow=True), _text('line', 92, 3.4, 'Poppins light', shadow=True)]),
    'Story or reel cover': dict(size=(1080, 1920), shape='Story 9:16', look='Cinematic', scene='in the lower half, open space above', layers=[
        _text('title', 22, 7.5, 'Bebas', shadow=True), _text('line', 34, 2.6, 'Poppins', back='#ffffff', color='#141415', corner=50)]),
    'Event poster': dict(size=(1600, 2400), shape='Tall 2:3', look='Travel poster', scene='bold composition, large calm sky', layers=[
        _text('title', 14, 11, 'Bebas', shadow=True), _shape('Rectangle', 50, 92, 100, '#141415', stretch=40, needs='line'),
        _text('line', 92, 3.6, 'Poppins', color='#ffd166')]),
    'Film poster': dict(size=(1600, 2400), shape='Tall 2:3', look='Film noir', scene='dramatic light, dark lower third', layers=[
        _text('title', 80, 9, 'Abril', shadow=True), _text('line', 91, 2.2, 'Poppins light')]),
    'Book cover': dict(size=(1600, 2400), shape='Tall 2:3', look='Fantasy', scene='symmetrical composition, space at the top', layers=[
        _text('title', 17, 9.5, 'Serif', shadow=True), _shape('Line', 50, 30, 24, '#ffffff', stretch=20, needs='title'), _text('line', 93, 3, 'Poppins light', shadow=True)]),
    'Sale banner': dict(size=(1536, 640), shape='Banner 21:9', look='Product ad', scene='on the right side, plain bright background on the left', layers=[
        _text('title', 40, 24, 'Anton', 28, width=48, color='#141415'), _shape('Badge', 88, 24, 15, '#e5261f', needs='extra'),
        _text('extra', 24, 9, 'Bebas', 88, width=13), _text('line', 80, 8, 'Poppins', 28, width=48, back='#141415', corner=20)], extra='50% off'),
    'Podcast or album cover': dict(size=(2048, 2048), shape='Square 1:1', look='Flat vector', scene='simple shapes, strong colours', layers=[
        _text('title', 80, 13, 'Anton', shadow=True), _text('line', 93, 4, 'Poppins', shadow=True)]),
    'Quote': dict(size=(1080, 1080), shape='Square 1:1', look='Watercolour', scene='soft and out of focus, calm background', layers=[
        _shape('Rectangle', 50, 50, 82, '#ffffff', stretch=118, corner=5, opacity=82, needs='title line'), _text('title', 45, 6.5, 'Serif', color='#1c1a17', width=68),
        _text('line', 72, 3.2, 'Poppins light', color='#52504a', width=68)]),
    'Greeting card': dict(size=(1240, 1748), shape='Tall 2:3', look='Watercolour', scene='festive border, empty bright centre', layers=[
        _text('title', 42, 8.5, 'Pacifico', color='#b3360f', width=74), _text('line', 60, 3, 'Poppins light', color='#3a3834', width=66)]),
    'Logo': dict(size=(1024, 1024), shape='Square 1:1', look='Logo', scene='simple flat symbol, centred, plain white background', layers=[
        _text('title', 86, 9, 'Poppins', color='#141415'), _text('line', 95, 3.4, 'Poppins light', color='#52504a')]),
    'Sticker': dict(size=(1024, 1024), shape='Square 1:1', look='Sticker', scene='single sticker, centred, plain white background', layers=[
        _text('title', 88, 12, 'Lobster', outline=True)]),
}


def _fit_words(design: list[dict], size: tuple[int, int]):
    """Makes long words smaller until they stay inside the picture and do not touch the other words."""
    width, height = (max(1, round(x * 500 / max(size))) for x in size)
    texts = [layer for layer in design if layer['kind'] == 'text']

    def box(layer):
        part = layers.sprite(layer, width, height)
        x, y = layer['x'] * width / 100, layer['y'] * height / 100
        return x - part.width / 2, y - part.height / 2, x + part.width / 2, y + part.height / 2

    for layer in sorted(texts, key=lambda x: x['size'], reverse=True):
        others = [box(x) for x in texts if x is not layer]
        for _ in range(30):
            left, top, right, bottom = box(layer)
            free = all(right <= a or left >= c or bottom <= b or top >= d for a, b, c, d in others)
            if free and min(left, top, width - right, height - bottom) >= 0:
                break
            layer['size'] = max(1, layer['size'] * 0.92)


def design_layers(name: str, title: str | None, line: str | None, extra: str | None) -> list[dict]:
    """The layers of a template with the user's words. Layers without words are left out."""
    words = {'title': (title or '').strip(), 'line': (line or '').strip(), 'extra': (extra or '').strip()}
    result = []
    for spec in TEMPLATES[name]['layers']:
        needs = spec['text'].strip('{}') if spec['kind'] == 'text' else spec['needs']
        if not any(words[x] for x in needs.split()):
            continue
        layer = layers.clean_layer(spec | {'id': f'{name[:6]}{len(result)}'})
        if layer['kind'] == 'text':
            layer['text'] = words[needs]
        result.append(layer)
    _fit_words(result, TEMPLATES[name]['size'])
    return result


def design_run(name: str, subject: str | None, count: int = 2) -> dict:
    if name not in TEMPLATES:
        raise StudioError('Choose a design first.')
    if not (subject or '').strip():
        raise StudioError('Describe what should be in the picture.')
    template = TEMPLATES[name]
    return {'prompt': f'{subject.strip()}, {template["scene"]}', 'style_selections': look_styles(template['look']), 'image_number': int(count), 'negative_prompt': _NO_TEXT,
            'aspect_ratios_selection': modules.config.add_ratio(SIZE_PRESETS[template['shape']]), 'input_image_checkbox': False}


def fit(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    return ImageOps.fit(image.convert('RGB'), size, Image.Resampling.LANCZOS)


def _sidecar(root: str, path: str) -> str:
    return os.path.join(root, 'studio', 'designs', os.path.basename(path) + '.json')


def save_design(root: str, path: str, background: str, design: list[dict]):
    """Remembers what a finished picture was made of, so its words can still be changed later."""
    os.makedirs(os.path.dirname(_sidecar(root, path)), exist_ok=True)
    with Image.open(path) as image:
        size = list(image.size)
    with open(_sidecar(root, path), 'w', encoding='utf-8') as file:
        json.dump({'background': os.path.relpath(background, root).replace(os.sep, '/'), 'size': size, 'layers': design}, file, ensure_ascii=False)


def load_design(root: str, path: str) -> tuple[Image.Image, list[dict]] | None:
    """The picture without its layers, and the layers. None for an ordinary picture."""
    try:
        with open(_sidecar(root, path), encoding='utf-8') as file:
            stored = json.load(file)
        with Image.open(os.path.join(root, stored['background'])) as image:
            return fit(image, tuple(stored['size'])), layers.parse_layers(stored['layers'])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _backdrop(size: tuple[int, int], dark: bool) -> Image.Image:
    """A quiet stand-in for the picture that does not exist yet."""
    width, height = size
    down, across = np.linspace(0, 1, height)[:, None], np.linspace(0, 1, width)[None, :]
    shade = (46 + 34 * down + 14 * across) if dark else (226 - 26 * down + 10 * across)
    image = Image.fromarray(np.repeat(shade[..., None], 3, axis=2).astype(np.uint8))
    draw = ImageDraw.Draw(image)
    draw.ellipse((width * 0.62, height * 0.3, width * 0.62 + height * 0.22, height * 0.52), fill=(120, 120, 124) if dark else (178, 178, 180))
    draw.polygon([(width * 0.35, height), (width * 0.66, height * 0.5), (width, height * 0.92), (width, height)], fill=(66, 66, 70) if dark else (196, 196, 198))
    return image.filter(ImageFilter.GaussianBlur(height / 160))


def design_preview(name: str, title: str | None, line: str | None, extra: str | None) -> Image.Image:
    size = TEMPLATES[name]['size']
    scale = 900 / max(size)
    design = design_layers(name, title or 'Your title', line or 'A short line', extra or TEMPLATES[name].get('extra', ''))
    dark = next((layers.is_light(layers.parse_color(x['color'])) for x in design if x['kind'] == 'text' and not x['back']), True)
    return layers.draw_layers(_backdrop((round(size[0] * scale), round(size[1] * scale)), dark), design)


def template_cards(chosen: str) -> str:
    cards = ''.join(f'<button type="button" class="template{" selected" if name == chosen else ""}" data-name="{html.escape(name)}" '
                    f'onclick="studio_send(\'template_pick\', this.dataset.name)"><img src="{_card_picture(name)}" alt="" loading="lazy">'
                    f'<span>{html.escape(name)}</span><i>{t["size"][0]} × {t["size"][1]}</i></button>' for name, t in TEMPLATES.items())
    return f'<div class="templates">{cards}</div>'


_cards = {}


def _card_picture(name: str) -> str:
    if name not in _cards:
        _cards[name] = _data_uri(design_preview(name, *_EXAMPLES.get(name, ('Your title', 'A short line'))[:2], None), 320)
    return _cards[name]


_EXAMPLES = {
    'YouTube thumbnail': ('7 days in the wild', 'No tent, no food'), 'Instagram post': ('Slow mornings', 'New on the menu'),
    'Story or reel cover': ('Behind the scenes', 'Episode 4'), 'Event poster': ('Summer night market', '12 July, 6 pm, Old Harbour'),
    'Film poster': ('The last lighthouse', 'Some lights should stay off'), 'Book cover': ('The glass forest', 'A novel'),
    'Sale banner': ('Spring sale', 'This weekend only'), 'Podcast or album cover': ('Night shift', 'Stories after dark'),
    'Quote': ('Start where you are', 'Use what you have'), 'Greeting card': ('Happy birthday', 'Wishing you a wonderful year'),
    'Logo': ('Northwind', 'Coffee roasters'), 'Sticker': ('Good vibes', ''),
}

# ---------- product photos ----------

SCENES = {
    'White studio': 'on a seamless white background, soft shadow, studio lighting',
    'Warm wood': 'on a rustic wooden table, warm window light, blurred kitchen background',
    'Marble': 'on a white marble surface, bright clean bathroom, soft daylight',
    'Stone and water': 'on a wet dark stone, water drops, misty background',
    'Beach': 'on sand by the sea, blue sky, bright sunlight',
    'Forest': 'on a mossy rock in a green forest, sun rays through the trees',
    'City night': 'on a wet street at night, neon lights, blurred city background',
    'Cosy home': 'on a table in a cosy living room, warm lamps, blurred plants',
    'Podium': 'on a round pastel podium, minimal set, soft shadows',
    'Flowers': 'surrounded by fresh flowers, soft pastel light',
    'Silk': 'on flowing satin fabric, elegant folds, luxury advertising light',
    'Christmas': 'on a festive table with pine branches, warm fairy lights, blurred background',
}


def place_product(cut: np.ndarray, shape: str, size: float = 55, lower: float = 58) -> tuple[np.ndarray, np.ndarray]:
    """Puts the cut-out product on a plain canvas. Returns the picture and the mask of the product, both H × W × 3."""
    if shape not in SIZE_PRESETS:
        raise StudioError('Choose a shape first.')
    width, height = (int(x) for x in SIZE_PRESETS[shape].split('*'))
    product = Image.fromarray(cut).convert('RGBA')
    box = product.getchannel('A').point(lambda a: 255 * (a > 20)).getbbox()
    if box is None:
        raise StudioError('No product was found in this picture. Try one with a plain background.')
    product = product.crop(box)
    scale = min(width * size / 100 / product.width, height * size / 100 / product.height)
    product = product.resize((max(1, round(product.width * scale)), max(1, round(product.height * scale))), Image.Resampling.LANCZOS)
    at = (width - product.width) // 2, round(min(max(height * lower / 100 - product.height / 2, 0), height - product.height))
    sheet, mask = Image.new('RGB', (width, height), (200, 200, 200)), Image.new('L', (width, height))
    sheet.paste(product, at, product)
    mask.paste(product.getchannel('A'), at)
    return np.array(sheet), np.repeat(np.array(mask)[:, :, None], 3, axis=2)


def product_runs(image: np.ndarray, mask: np.ndarray, shape: str, about: str | None, scenes: list[str], own: str | None, count: int = 1) -> list[tuple[str, dict]]:
    """One run for every background, as (name, values)."""
    chosen = [(name, SCENES[name]) for name in scenes or [] if name in SCENES] + [(x.strip(), x.strip()) for x in (own or '').splitlines() if x.strip()]
    if not chosen:
        raise StudioError('Choose at least one background.')
    if len(chosen) > MAX_JOBS:
        raise StudioError(f'That is {len(chosen)} backgrounds. The limit is {MAX_JOBS} at a time.')
    subject = f'product photo of {about.strip()}' if (about or '').strip() else 'product photo'
    base = {'input_image_checkbox': True, 'current_tab': 'inpaint', 'inpaint_input_image': {'image': image, 'mask': np.zeros_like(image)},
            'inpaint_additional_prompt': '', 'inpaint_engine': modules.config.default_inpaint_engine_version, 'inpaint_strength': 1.0,
            'inpaint_erode_or_dilate': 0, 'outpaint_selections': [], 'inpaint_disable_initial_latent': True, 'inpaint_respective_field': 1.0,
            'inpaint_advanced_masking_checkbox': True, 'inpaint_mask_image': mask, 'invert_mask_checkbox': True,
            'mixing_image_prompt_and_vary_upscale': False, 'mixing_image_prompt_and_inpaint': False, 'image_number': int(count),
            'style_selections': look_styles('Photo')}
    return [(name, base | {'prompt': f'{subject}, {scene}'}) for name, scene in chosen]


# ---------- settings test ----------

NOTHING = 'Nothing'


def test_axes() -> dict[str, tuple[str, dict]]:
    """What can be compared: name -> (worker input, {label: value})."""
    model_name = lambda name: os.path.splitext(os.path.basename(name))[0]
    return {
        'Model': ('base_model', {model_name(x): x for x in modules.config.model_filenames}),
        'Speed or quality': ('performance_selection', {x: x for x in flags.Performance.values()}),
        'Prompt strength': ('guidance_scale', {str(x): float(x) for x in (2, 3, 4, 5, 7, 10)}),
        'Sharpness': ('sharpness', {str(x): float(x) for x in (0, 2, 5, 10, 20)}),
        'Look': ('style_selections', {name: look_styles(name) for name in LOOKS}),
        'Sampler': ('sampler_name', {x: x for x in ('dpmpp_2m_sde_gpu', 'dpmpp_3m_sde_gpu', 'euler', 'euler_ancestral', 'dpmpp_2m', 'lcm') if x in flags.sampler_list}),
    }


def test_runs(prompt: str | None, across: str, across_values: list[str], down: str, down_values: list[str]) -> tuple[list[tuple[str, dict]], list[str], list[str]]:
    """Returns the runs row by row, and the names of the columns and rows."""
    if not (prompt or '').strip():
        raise StudioError('Type a prompt first.')
    axes = test_axes()
    if across not in axes or not across_values:
        raise StudioError('Choose at least one value to compare.')
    if down == across:
        raise StudioError('Choose two different things to compare, or "Nothing" for the rows.')
    rows = [x for x in down_values or [] if x in axes[down][1]] if down in axes else []
    if down in axes and not rows:
        raise StudioError('Choose at least one value for the rows, or "Nothing".')
    columns, rows = [x for x in across_values if x in axes[across][1]], rows or ['']
    if len(columns) * len(rows) > MAX_JOBS:
        raise StudioError(f'That is {len(columns) * len(rows)} pictures. The limit is {MAX_JOBS} at a time.')
    runs = []
    for row in rows:
        for column in columns:
            values = {'prompt': prompt.strip(), 'image_number': 1, axes[across][0]: axes[across][1][column]}
            if row:
                values[axes[down][0]] = axes[down][1][row]
            runs.append((' · '.join(filter(None, [column, row])), values))
    return runs, columns, rows


def grid_preview(columns: list[str], rows: list[str]) -> Image.Image:
    empty = [Image.new('RGB', (180, 140), '#2e2e31') for _ in range(len(columns) * len(rows))]
    return layers.labelled_grid(empty, columns, rows, 180)
