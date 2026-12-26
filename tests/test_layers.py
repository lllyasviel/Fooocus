import json
import os
import random
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

import modules.config
from modules import layers, model_links


def offline(*args, **kwargs):
    raise model_links.LinkError('offline')


def flat(color='black', size=(400, 300)):
    return Image.new('RGB', size, color)


def changed(before, after):
    """Bounding box of what is different, in percent."""
    ys, xs = np.where(np.abs(np.asarray(before).astype(int) - np.asarray(after).astype(int)).max(axis=2) > 60)
    return None if not len(xs) else (100 * xs.min() / before.width, 100 * ys.min() / before.height,
                                     100 * (xs.max() + 1) / before.width, 100 * (ys.max() + 1) / before.height)


class LayerCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        for patch in (mock.patch.object(modules.config, 'path_outputs', folder.name),
                      mock.patch.object(modules.config, 'path_vae_approx', os.path.join(folder.name, 'm', 'v')),
                      mock.patch.object(model_links, 'download', offline), mock.patch.object(layers, '_unavailable_fonts', set())):
            patch.start()
            self.addCleanup(patch.stop)
        self.root = folder.name


class TestLayers(LayerCase):
    def test_no_layers_changes_nothing(self):
        image = flat('red')
        for nothing in ('', None, '[]', 'not json', '{"a": 1}', '[1, null]', [{'kind': 'text', 'text': '  '}], [{'kind': 'image', 'src': ''}]):
            self.assertEqual(layers.draw_layers(image, nothing).tobytes(), image.tobytes(), nothing)

    def test_layers_land_where_they_were_dragged(self):
        white = layers.store_image(flat('white', (50, 50)))
        for x, y in ((25, 25), (50, 50), (80, 30)):
            for layer in (dict(kind='shape', shape='Circle', size=10), dict(kind='text', text='HH', size=10), dict(kind='image', src=white, size=10)):
                left, top, right, bottom = changed(flat(), layers.draw_layers(flat(), [layer | dict(x=x, y=y, color='#ffffff')]))
                self.assertAlmostEqual((left + right) / 2, x, delta=1.5, msg=layer)
                self.assertAlmostEqual((top + bottom) / 2, y, delta=3, msg=layer)

    def test_the_last_layer_is_on_top_and_opacity_fades(self):
        red, blue = (dict(kind='shape', shape='Rectangle', size=60, stretch=200, color=c) for c in ('#ff0000', '#0000ff'))
        self.assertEqual(layers.draw_layers(flat(), [red, blue]).getpixel((200, 150)), (0, 0, 255))
        self.assertEqual(layers.draw_layers(flat(), [blue, red]).getpixel((200, 150)), (255, 0, 0))
        self.assertAlmostEqual(layers.draw_layers(flat(), [red | dict(opacity=50)]).getpixel((200, 150))[0], 128, delta=2)
        self.assertEqual(layers.draw_layers(flat(), [red | dict(opacity=0)]).tobytes(), flat().tobytes())

    def test_turning_goes_clockwise(self):
        arrow = dict(kind='shape', shape='Arrow', size=40, color='#ffffff', stretch=100)
        down = np.asarray(layers.draw_layers(flat(), [arrow | dict(angle=90)]).convert('L'))  # the tip pointed right, now down
        rows = np.where(down.max(axis=1) > 128)[0]
        self.assertLess((down[rows[-5]] > 128).sum(), (down[rows[len(rows) // 2 + 25]] > 128).sum())

    def test_long_text_stays_inside_its_width(self):
        for text in ('many words that need several lines to fit in here', 'Donaudampfschifffahrtsgesellschaftskapitän', 'नमस्ते दुनिया यह एक लंबा वाक्य है'):
            box = changed(flat(), layers.draw_layers(flat(), [dict(kind='text', text=text, size=12, width=60, color='#ffffff')]))
            self.assertLessEqual(box[2] - box[0], 63, text)

    def test_nine_positions_keep_away_from_the_edge(self):
        third = lambda middle: 0 if middle < 33 else 2 if middle > 67 else 1
        for kind in (dict(kind='text', text='Hi', size=10), dict(kind='shape', shape='Star', size=15)):
            for name, (column, row) in layers.POSITIONS.items():
                layer = layers.place_layer(layers.clean_layer(kind | dict(color='#ffffff')), name, 400, 300)
                left, top, right, bottom = changed(flat(), layers.draw_layers(flat(), [layer]))
                self.assertGreater(min(left, top, 100 - right, 100 - bottom), 1, name)
                self.assertEqual([third((left + right) / 2), third((top + bottom) / 2)], [column, row], name)

    def test_whatever_the_page_sends_never_breaks_the_picture(self):
        rng, odd = random.Random(5), [None, '', 'x', -1e9, 1e9, float('nan'), float('inf'), [], {}, '../../secret.png', 'a' * 5000, True, 0, 50]
        keys = list(layers.FIELDS) + ['id', 'kind', 'text', 'font', 'align', 'shape', 'color', 'back', 'outline', 'shadow', 'src']
        for i in range(150):
            raw = [{key: rng.choice(odd + list(layers.KINDS) + layers.SHAPES[:3]) for key in rng.sample(keys, 9)} for _ in range(rng.randint(1, 3))]
            size = rng.choice([(1, 1), (3, 90), (64, 48)])
            with self.subTest(raw=raw, size=size):
                self.assertEqual(layers.draw_layers(flat(size=size), raw).size, size)
        self.assertEqual(len(layers.parse_layers(json.dumps([{'kind': 'text'}] * 500))), layers.MAX_LAYERS)

    def test_a_layer_can_only_use_pictures_that_were_added(self):
        for src in ('../library.json', '/etc/passwd', '..\\x.png', 'a' * 24, 'a' * 24 + '.png/..'):
            self.assertEqual(layers.clean_layer(dict(kind='image', src=src))['src'], '', src)

    def test_a_missing_font_is_asked_for_only_once(self):
        with mock.patch.object(model_links, 'download', side_effect=model_links.LinkError('offline')) as asked:
            for _ in range(3):
                layers.font('Anton', 20)
        self.assertEqual(asked.call_count, 1)


class TestFramesAndCollages(LayerCase):
    def test_frames_never_cut_the_picture(self):
        for size in ((400, 300), (300, 400), (2, 2)):
            image = flat('#336699', size)
            for name in layers.FRAMES:
                for amount in (0, 5, 30, None):
                    framed = layers.add_frame(image, name, amount, '#ffffff')
                    self.assertGreaterEqual(framed.width, size[0])
                    self.assertGreaterEqual(framed.height, size[1])
                    if min(size) > 2:
                        inside = (framed.width // 2, framed.height // 2 - (framed.height // 9 if name == 'Polaroid' else 0))
                        self.assertEqual(framed.getpixel(inside), (0x33, 0x66, 0x99), name)
        self.assertEqual(layers.add_frame(image, 'None', 5).tobytes(), image.tobytes())

    def test_collage_cells_cover_everything_without_overlap(self):
        for layout in layers.COLLAGES:
            for count in range(1, 13):
                cells = layers.collage_cells(count, layout)
                self.assertEqual(len(cells), count)
                cover = np.zeros((420, 420), int)
                for left, top, right, bottom in cells:
                    cover[round(top * 420):round(bottom * 420), round(left * 420):round(right * 420)] += 1
                self.assertEqual((cover.min(), cover.max()), (1, 1), (layout, count))

    def test_every_picture_is_in_the_collage(self):
        colors = [(250, 10, 10), (10, 250, 10), (10, 10, 250), (250, 250, 10), (10, 250, 250)]
        for layout in layers.COLLAGES:
            for ratio in (1, 16 / 9, 9 / 16):
                sheet = layers.collage([flat(c, (90, 40)) for c in colors], layout, ratio, gap=3, corner=10, background='#808080', longest=600)
                self.assertAlmostEqual(sheet.width / sheet.height, ratio, delta=0.01)
                self.assertTrue(set(colors) <= {c for _, c in sheet.getcolors(400000)}, layout)
                self.assertEqual(sheet.getpixel((0, 0)), (128, 128, 128))

    def test_rows(self):
        self.assertEqual([layers.rows_of(n, 2) for n in range(1, 7)], [[1], [2], [1, 2], [2, 2], [1, 2, 2], [2, 2, 2]])

    def test_grid_has_a_place_for_every_run(self):
        colors = [(40 * i + 20, 0, 200) for i in range(6)]
        sheet = layers.labelled_grid([flat(c, (80, 60)) for c in colors], ['a', 'b', 'c'], ['one', 'two'], 200)
        found = {c: np.argwhere((np.asarray(sheet) == c).all(axis=2)).mean(axis=0) for c in colors}
        self.assertTrue(found[colors[0]][1] < found[colors[1]][1] < found[colors[2]][1])  # columns from left to right
        self.assertLess(found[colors[2]][0], found[colors[3]][0])  # then the next row

    def test_seam_check_tells_repeating_pictures_apart(self):
        x, y = np.meshgrid(np.arange(256), np.arange(256))
        smooth = Image.fromarray((127 + 60 * np.sin(2 * np.pi * x / 128) + 60 * np.sin(2 * np.pi * y / 64)).astype(np.uint8))
        slope = Image.fromarray(((x + y) / 2).astype(np.uint8))
        self.assertLess(layers.seam_strength(smooth), 1.6)
        self.assertGreater(layers.seam_strength(slope), 20)


if __name__ == '__main__':
    unittest.main()
