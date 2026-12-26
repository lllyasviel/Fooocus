import json
import random
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

import modules.config
from modules import layers, model_links, photo_editor
from modules.photo_editor import edit, finish


def setUpModule():
    """The fonts that come with the program are enough here."""
    for patch in (mock.patch.object(model_links, 'download', side_effect=model_links.LinkError('offline')),):
        patch.start()
        unittest.addModuleCleanup(patch.stop)


def picture(width=60, height=40, seed=0):
    return Image.fromarray(np.random.default_rng(seed).integers(0, 256, (height, width, 3), dtype=np.uint8))


def flat(value, width=60, height=40):
    return Image.new('RGB', (width, height), (value, value, value))


def pixels(image):
    return np.asarray(image).astype(int)


class TestEdit(unittest.TestCase):
    def test_nothing_chosen_changes_nothing(self):
        for size in [(60, 40), (1, 1), (7, 300)]:
            image = picture(*size)
            np.testing.assert_array_equal(pixels(edit(image, {})), pixels(image))

    def test_the_original_is_never_modified(self):
        image = picture()
        before = pixels(image).copy()
        for work in (lambda s: edit(image, s, longest=30), lambda s: finish(image, s)):
            work(dict(brightness=50, blur=20, frame='Polaroid', layers='[{"kind": "shape", "shape": "Star"}]'))
        np.testing.assert_array_equal(pixels(image), before)

    def test_any_mix_of_settings_gives_a_valid_picture(self):
        rng = random.Random(11)
        amount = lambda: rng.choice([0, 0, -100, 100, rng.randint(-100, 100)])
        positive = lambda: rng.choice([0, 0, 100, rng.randint(0, 100)])
        for i in range(150):
            settings = dict(
                ratio=rng.choice(list(photo_editor.RATIOS)), frame=rng.choice(layers.FRAMES), frame_size=rng.choice([0, 5, 30]),
                crop=rng.choice(['', None, 'x', '1,2,3', '90,90,10,10', '0,0,100,100', '-50,20,500,21', 'nan,nan,nan,nan', '99,99,100,100', '5,5,5.5,90']),
                frame_color=rng.choice(['#000000', 'rgb(1, 2, 3)', 'nonsense', None]),
                turn=rng.choice(list(photo_editor.TURNS)), mirror=rng.random() < .5, upside_down=rng.random() < .5,
                straighten=rng.choice([0, -45, 45, rng.uniform(-45, 45)]), auto=rng.random() < .3,
                brightness=amount(), contrast=amount(), saturation=amount(), warmth=amount(), sharpness=positive(),
                blur=positive(), vignette=positive(), grain=positive(), filter=rng.choice(photo_editor.FILTERS),
                layers=json.dumps([dict(kind='text', text=rng.choice(['', '  ', 'short', 'a much longer line that has to wrap somewhere', 'zwei\n\nZeilen 猫']),
                                        font=rng.choice(list(layers.FONTS)), size=rng.choice([1, 8, 60]), outline=rng.random() < .5)]))
            source = picture(rng.choice([1, 3, 50, 97]), rng.choice([1, 2, 40, 131]), i)
            with self.subTest(settings=settings, size=source.size):
                result = finish(source, settings)
                self.assertEqual(result.mode, 'RGB')
                self.assertGreaterEqual(min(result.size), 1)

    def test_crop_shapes(self):
        for name, ratio in photo_editor.RATIOS.items():
            for size in [(1200, 700), (500, 1300)]:
                result = edit(flat(9, *size), dict(ratio=name))
                self.assertAlmostEqual(result.width / result.height, ratio or size[0] / size[1], delta=0.01)
                self.assertTrue(result.width == size[0] or result.height == size[1])  # as large as possible

    def test_crop_position(self):
        image = Image.new('RGB', (100, 50))
        image.paste((255, 0, 0), (0, 0, 50, 50))
        self.assertEqual(edit(image, dict(crop='0,0,50,100')).getcolors(), [(2500, (255, 0, 0))])
        self.assertEqual(edit(image, dict(crop='50,0,100,100')).getcolors(), [(2500, (0, 0, 0))])
        self.assertEqual(edit(image, dict(crop='10,20,60,80')).size, (50, 30))
        self.assertEqual(edit(image, dict(ratio='1:1', crop='10,20,60,80')).size, (50, 30))  # the dragged box counts

    def test_the_whole_picture_stays_visible_while_cropping(self):
        settings = dict(ratio='1:1', crop='10,20,60,80', frame='Border', turn='90°')
        self.assertEqual(edit(picture(100, 50), settings, cropping=True).size, (50, 100))
        for name, ratio in photo_editor.RATIOS.items():  # the box that is shown is the part that is kept
            left, top, right, bottom = photo_editor.crop_box('', name, 1200, 700)
            self.assertAlmostEqual((right - left) * 12 / ((bottom - top) * 7), ratio or 12 / 7, places=3)
            self.assertEqual((left + right, top + bottom), (100, 100))

    def test_turning_and_mirroring(self):
        image = picture()
        source = pixels(image)
        np.testing.assert_array_equal(pixels(edit(image, dict(turn='90°'))), np.rot90(source, -1))
        np.testing.assert_array_equal(pixels(edit(image, dict(turn='180°'))), np.rot90(source, 2))
        np.testing.assert_array_equal(pixels(edit(image, dict(turn='270°'))), np.rot90(source, 1))
        np.testing.assert_array_equal(pixels(edit(image, dict(mirror=True))), source[:, ::-1])
        np.testing.assert_array_equal(pixels(edit(image, dict(upside_down=True))), source[::-1])

    def test_straighten_leaves_no_empty_corners(self):
        for angle in (-45, -10, 3, 20, 45):
            result = pixels(edit(flat(200, 300, 180), dict(straighten=angle)))
            self.assertGreater(result.min(), 190, angle)

    def test_light_and_colour_move_the_right_way(self):
        grey, colour = flat(100), Image.new('RGB', (10, 10), (180, 90, 60))
        self.assertGreater(pixels(edit(grey, dict(brightness=40))).mean(), 105)
        self.assertLess(pixels(edit(grey, dict(brightness=-40))).mean(), 95)
        self.assertLess(pixels(edit(grey, dict(contrast=40))).mean(), 95)
        r, _, b = edit(grey, dict(warmth=60)).getpixel((0, 0))
        self.assertGreater(r, b)
        for change in (dict(saturation=-100), dict(filter='Black and white')):
            r, g, b = edit(colour, change).getpixel((0, 0))
            self.assertLessEqual(max(r, g, b) - min(r, g, b), 1)
        for name in photo_editor.FILTERS[1:]:
            self.assertNotEqual(edit(colour, dict(filter=name)).getpixel((0, 0)), (180, 90, 60), name)

    def test_vignette_darkens_corners_not_the_middle(self):
        result = pixels(edit(flat(200, 101, 101), dict(vignette=100)))
        self.assertLess(result[0, 0, 0], 60)
        self.assertGreaterEqual(result[50, 50, 0], 199)

    def test_preview_looks_like_the_saved_picture(self):
        rows, columns = np.mgrid[0:900, 0:1500]
        image = Image.fromarray(np.stack([columns / 6, rows / 4, 255 - columns / 6], -1).astype(np.uint8))
        on_top = json.dumps([dict(text='Hello', size=20, y=30), dict(kind='shape', shape='Heart', y=70, angle=30, color='#ff0000')])
        settings = dict(crop='10,10,70,90', brightness=20, contrast=15, vignette=60, blur=30, filter='Faded film', frame='Film', layers=on_top)
        small, large = layers.draw_layers(edit(image, settings, longest=500), on_top), finish(image, settings)
        self.assertLess(np.abs(pixels(large.resize(small.size)) - pixels(small)).mean(), 4)


class TestSave(unittest.TestCase):
    def test_formats_and_sizes(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(modules.config, 'path_outputs', folder):
            image = picture(1500, 600)
            for file_format, kind in [('png', 'PNG'), ('jpeg', 'JPEG'), ('webp', 'WEBP')]:
                for size, longest in photo_editor.SIZES.items():
                    path = photo_editor.save(image, file_format, size, 80)
                    self.assertTrue(path.startswith(folder))
                    with Image.open(path) as saved:
                        self.assertEqual((saved.format, max(saved.size)), (kind, min(1500, longest or 1500)))  # never enlarged
            self.assertEqual(image.size, (1500, 600))


if __name__ == '__main__':
    unittest.main()
