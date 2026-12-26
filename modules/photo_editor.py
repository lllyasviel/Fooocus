"""Photo editor of the Studio layout: crop, light, colour, filters, frames and layers. Runs on the CPU, no AI involved."""
import os

import numpy as np
from PIL import Image, ImageFilter, ImageOps

import modules.config
from modules import layers
from modules.util import generate_temp_filename

RATIOS = {'Original': None, '1:1': 1 / 1, '4:5': 4 / 5, '9:16': 9 / 16, '3:2': 3 / 2, '2:3': 2 / 3, '16:9': 16 / 9, '21:9': 21 / 9}
TURNS = {'0°': 0, '90°': 1, '180°': 2, '270°': 3}
FILTERS = ['None', 'Black and white', 'Sepia', 'Faded film', 'Cold steel', 'Golden', 'High contrast']
SIZES = {'Original size': None, '4096 px': 4096, '2048 px': 2048, '1080 px': 1080, '512 px': 512}

# every setting at the value that changes nothing; amounts run from -100 to 100 or 0 to 100
DEFAULTS = dict(
    ratio='Original', crop='', turn='0°', mirror=False, upside_down=False, straighten=0,
    auto=False, brightness=0, contrast=0, saturation=0, warmth=0, sharpness=0, blur=0, vignette=0, grain=0, filter='None',
    frame='None', frame_size=5, frame_color='#ffffff', layers='')

LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def crop_box(crop: str, ratio: str, width: int, height: int) -> tuple[float, float, float, float]:
    """Left, top, right and bottom in percent: the dragged box, or else the largest one with the chosen shape."""
    try:
        left, top, right, bottom = (min(max(float(x), 0.0), 100.0) for x in crop.split(','))
        if right - left >= 1 and bottom - top >= 1:
            return left, top, right, bottom
    except (ValueError, AttributeError):
        pass
    shape = (RATIOS.get(ratio) or width / height) * height / width  # width compared to height, both in percent
    w, h = min(100.0, 100 * shape), min(100.0, 100 / shape)
    return (100 - w) / 2, (100 - h) / 2, (100 + w) / 2, (100 + h) / 2


def _turn(image: Image.Image, s: dict) -> Image.Image:
    for _ in range(TURNS[s['turn']]):
        image = image.transpose(Image.Transpose.ROTATE_270)  # clockwise
    if s['mirror']:
        image = ImageOps.mirror(image)
    if s['upside_down']:
        image = ImageOps.flip(image)

    width, height = image.size
    if s['straighten']:
        # turn, then cut to the largest centred area without empty corners
        angle = np.radians(abs(s['straighten']))
        scale = 1 / (np.cos(angle) + np.sin(angle) * max(width / height, height / width))
        image = image.rotate(-s['straighten'], Image.Resampling.BICUBIC)
        w, h = max(1, int(width * scale)), max(1, int(height * scale))
        left, top = (width - w) // 2, (height - h) // 2
        image = image.crop((left, top, left + w, top + h))
    return image


def _crop(image: Image.Image, s: dict) -> Image.Image:
    width, height = image.size
    left, top, right, bottom = crop_box(s['crop'], s['ratio'], width, height)
    left, top = min(round(left * width / 100), width - 1), min(round(top * height / 100), height - 1)
    right, bottom = max(round(right * width / 100), left + 1), max(round(bottom * height / 100), top + 1)
    return image if (left, top, right, bottom) == (0, 0, width, height) else image.crop((left, top, right, bottom))


def _light_and_colour(image: Image.Image, s: dict) -> Image.Image:
    if s['auto']:
        image = ImageOps.autocontrast(image, cutoff=0.5, preserve_tone=True)
    if not any(s[key] for key in ('brightness', 'contrast', 'saturation', 'warmth')) and s['filter'] == 'None':
        return image

    x = np.asarray(image, dtype=np.float32) / 255
    brightness, contrast, saturation, warmth = (s[key] / 100 for key in ('brightness', 'contrast', 'saturation', 'warmth'))
    grey = lambda v: (v @ LUMA)[..., None]
    if s['filter'] == 'Black and white':
        saturation = -1
    elif s['filter'] == 'Sepia':
        x = grey(x) * np.array([1.07, 0.92, 0.72], dtype=np.float32)
    elif s['filter'] == 'Faded film':
        x = 0.09 + (grey(x) + (x - grey(x)) * 0.75) * 0.84
    elif s['filter'] == 'Cold steel':
        x = (grey(x) + (x - grey(x)) * 0.6) * np.array([0.92, 1.0, 1.12], dtype=np.float32)
    elif s['filter'] == 'Golden':
        x = x * np.array([1.12, 1.02, 0.82], dtype=np.float32)
    elif s['filter'] == 'High contrast':
        x = (x - 0.5) * 1.45 + 0.5

    x = np.clip(x, 0, 1) ** (2 ** -brightness)
    x = (x - 0.5) * (1 + contrast) + 0.5
    x = grey(x) + (x - grey(x)) * (1 + saturation)
    x = x * np.array([1 + 0.2 * warmth, 1, 1 - 0.2 * warmth], dtype=np.float32)
    return Image.fromarray((np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8))


def _detail(image: Image.Image, s: dict) -> Image.Image:
    # distances follow the image size, so the small preview looks like the saved file
    longest = max(image.size)
    if s['blur']:
        image = image.filter(ImageFilter.GaussianBlur(longest * s['blur'] / 100 * 0.02))
    if s['sharpness']:
        image = image.filter(ImageFilter.UnsharpMask(radius=max(0.6, longest / 1000), percent=int(s['sharpness'] * 2), threshold=0))
    if not s['vignette'] and not s['grain']:
        return image

    width, height = image.size
    x = np.asarray(image, dtype=np.float32)
    if s['vignette']:
        across, down = np.linspace(-1, 1, width, dtype=np.float32), np.linspace(-1, 1, height, dtype=np.float32)
        x = x * (1 - s['vignette'] / 100 * 0.45 * (across[None, :] ** 2 + down[:, None] ** 2))[..., None]
    if s['grain']:
        scale = min(1.0, 1600 / longest)
        noise = np.random.default_rng(0).normal(0, s['grain'] / 100 * 32, (max(1, round(height * scale)), max(1, round(width * scale))))
        noise = np.asarray(Image.fromarray(noise.astype(np.float32)).resize((width, height), Image.Resampling.BILINEAR))
        x = x + noise[..., None]
    return Image.fromarray(np.clip(x, 0, 255).astype(np.uint8))


def _frame(image: Image.Image, s: dict) -> Image.Image:
    return layers.add_frame(image, s['frame'], s['frame_size'], s['frame_color'])


def edit(image: Image.Image, settings: dict, longest: int | None = None, cropping: bool = False) -> Image.Image:
    """Applies the settings (see DEFAULTS), except the layers, and returns a new RGB image.

    `longest` works on a smaller copy, for previews. `cropping` leaves the picture whole, so the crop box can be drawn on it.
    """
    s = DEFAULTS | settings
    image = image.convert('RGB')
    if longest is not None:
        image.thumbnail((longest, longest))
    for step in (_turn, _light_and_colour, _detail) if cropping else (_turn, _crop, _light_and_colour, _detail, _frame):
        image = step(image, s)
    return image


def finish(image: Image.Image, settings: dict) -> Image.Image:
    """The picture as it is saved: all settings and all layers."""
    return layers.draw_layers(edit(image, settings), settings.get('layers'))


def save_background(image: Image.Image, path: str) -> str:
    """The picture under the layers of a saved image, in a folder that is not part of the history."""
    background = os.path.join(modules.config.path_outputs, 'studio', 'designs', os.path.basename(path) + '.background.png')
    os.makedirs(os.path.dirname(background), exist_ok=True)
    image.save(background)
    return background


def save(image: Image.Image, file_format: str = 'png', size: str = 'Original size', quality: int = 92) -> str:
    """Saves the image next to the generated ones, so it shows up in the history."""
    if SIZES[size] is not None:
        image = image.copy()
        image.thumbnail((SIZES[size], SIZES[size]), Image.Resampling.LANCZOS)
    _, path, _ = generate_temp_filename(folder=modules.config.path_outputs, extension=file_format)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    image.save(path, **({} if file_format == 'png' else {'quality': int(quality)}))
    return path
