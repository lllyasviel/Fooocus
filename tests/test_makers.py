import os
import unittest
from unittest import mock

import numpy as np
import torch

import modules.config
from modules import layers, makers, studio, translate
from modules.seamless import seamless
from modules.studio import StudioError
from tests.test_layers import LayerCase, flat


class TestDesigns(LayerCase):
    def test_every_template_uses_things_that_exist(self):
        for name, template in makers.TEMPLATES.items():
            values = makers.design_run(name, 'a cat', 3)
            self.assertIn(template['look'], studio.LOOKS, name)
            self.assertIn(template['shape'], studio.size_choices(), name)
            self.assertIn(values['aspect_ratios_selection'], modules.config.available_aspect_ratios_labels, name)
            self.assertTrue(values['prompt'].startswith('a cat, '), name)
            self.assertEqual(values['image_number'], 3)
            width, height = (int(x) for x in studio.SIZE_PRESETS[template['shape']].split('*'))
            size = template['size']
            self.assertLess(abs(size[0] / size[1] / (width / height) - 1), 0.12, name)  # nothing important is cut away
            for layer in template['layers']:
                self.assertIn(layer.get('font', 'Poppins'), layers.FONTS)
                self.assertIn(layer.get('shape', 'Star'), layers.SHAPES)

    def test_the_users_words_are_in_the_design_and_empty_ones_leave_no_trace(self):
        for name in makers.TEMPLATES:
            full = makers.design_layers(name, 'My title', 'My line', 'Extra')
            texts = [x['text'] for x in full if x['kind'] == 'text']
            self.assertIn('My title', texts, name)
            self.assertNotIn('{', ''.join(texts), name)
            self.assertEqual(makers.design_layers(name, '', None, ' '), [], name)
        for title, line in (('My title', ''), ('', 'My line')):  # the panel behind a quote belongs to both
            self.assertEqual([x['kind'] for x in makers.design_layers('Quote', title, line, '')], ['shape', 'text'])

    def test_all_text_fits_inside_every_design(self):
        for name, template in makers.TEMPLATES.items():
            size = tuple(x // 2 for x in template['size'])
            for title in ('Hi', 'A title that is quite a bit longer than usual', 'words and more words ' * 12):
                boxes = []
                for layer in makers.design_layers(name, title, 'A short line under it', '50% off'):
                    if layer['kind'] == 'text':
                        part = layers.sprite(layer, *size)
                        left, top = layer['x'] / 100 * size[0] - part.width / 2, layer['y'] / 100 * size[1] - part.height / 2
                        right, bottom = left + part.width, top + part.height
                        slack = 0.02 * max(size)
                        self.assertGreater(min(left, top, size[0] - right, size[1] - bottom), -slack, (name, layer['text']))
                        for a, b, c, d in boxes:  # texts do not lie on each other
                            self.assertLess(min(min(right, c) - max(left, a), min(bottom, d) - max(top, b)), slack, (name, title))
                        boxes.append((left, top, right, bottom))

    def test_the_model_is_told_not_to_draw_letters_of_its_own(self):
        for name in makers.TEMPLATES:
            self.assertIn('letters', makers.design_run(name, 'a fox')['negative_prompt'])

    def test_a_design_needs_a_subject(self):
        for name, subject in (('Quote', ' '), ('Quote', None), ('Unknown', 'a cat')):
            with self.assertRaises(StudioError):
                makers.design_run(name, subject)

    def test_words_can_be_changed_later(self):
        background, done = (os.path.join(self.root, x) for x in ('back.png', 'done.png'))
        flat('red', (90, 160)).save(background)
        flat('blue', (54, 96)).save(done)
        design = makers.design_layers('Quote', 'One', 'Two', '')
        makers.save_design(self.root, done, background, design)
        image, found = makers.load_design(self.root, done)
        self.assertEqual((image.size, image.getpixel((5, 5)), [x['text'] for x in found]), ((54, 96), (255, 0, 0), [x['text'] for x in design]))
        self.assertIsNone(makers.load_design(self.root, background))
        os.remove(background)
        self.assertIsNone(makers.load_design(self.root, done))


class TestProducts(unittest.TestCase):
    def product(self, box=(10, 5, 30, 45), size=(80, 60)):
        cut = np.zeros((size[1], size[0], 4), np.uint8)
        cut[box[1]:box[3], box[0]:box[2]] = (200, 30, 30, 255)
        return cut

    def test_the_product_stays_whole_and_keeps_its_proportions(self):
        for shape in studio.SIZE_PRESETS:
            for size in (20, 55, 100):
                for lower in (0, 58, 100):
                    image, mask = makers.place_product(self.product(), shape, size, lower)
                    width, height = (int(x) for x in studio.SIZE_PRESETS[shape].split('*'))
                    self.assertEqual((image.shape, mask.shape), ((height, width, 3),) * 2)
                    ys, xs = np.where(mask[:, :, 0] > 127)
                    self.assertAlmostEqual(np.ptp(xs) / np.ptp(ys), 20 / 40, delta=0.03)
                    self.assertTrue((image[mask[:, :, 0] == 255] == (200, 30, 30)).all())

    def test_a_picture_without_a_product_is_explained(self):
        with self.assertRaises(StudioError):
            makers.place_product(np.zeros((9, 9, 4), np.uint8), 'Square 1:1')

    def test_one_run_for_every_background(self):
        image, mask = makers.place_product(self.product(), 'Square 1:1')
        runs = makers.product_runs(image, mask, 'Square 1:1', 'a red mug', ['Beach', 'Marble'], 'on the moon\n\n', 2)
        self.assertEqual([name for name, _ in runs], ['Beach', 'Marble', 'on the moon'])
        for _, values in runs:
            self.assertTrue(values['prompt'].startswith('product photo of a red mug, '))
            self.assertEqual((values['invert_mask_checkbox'], values['image_number']), (True, 2))  # the product is protected
            self.assertIs(values['inpaint_mask_image'], mask)
        with self.assertRaises(StudioError):
            makers.product_runs(image, mask, 'Square 1:1', '', [], ' ')


class TestSettingsTest(unittest.TestCase):
    def test_every_combination_once_and_in_reading_order(self):
        runs, columns, rows = makers.test_runs('a cat', 'Prompt strength', ['3', '7'], 'Speed or quality', ['Speed', 'Quality'])
        self.assertEqual([(x['guidance_scale'], x['performance_selection']) for _, x in runs], [(3, 'Speed'), (7, 'Speed'), (3, 'Quality'), (7, 'Quality')])
        self.assertEqual((columns, rows, runs[1][0]), (['3', '7'], ['Speed', 'Quality'], '7 · Speed'))
        self.assertEqual({x['image_number'] for _, x in runs}, {1})

    def test_one_row_when_nothing_is_chosen_for_the_rows(self):
        runs, _, rows = makers.test_runs('a cat', 'Look', ['Anime', 'Clay'], makers.NOTHING, [])
        self.assertEqual((len(runs), rows), (2, ['']))

    def test_mistakes_are_explained(self):
        for wrong in (('', 'Look', ['Clay'], makers.NOTHING, []), ('a', 'Look', [], makers.NOTHING, []), ('a', 'Look', ['Clay'], 'Look', ['Ink']),
                      ('a', 'Look', ['Clay'], 'Sharpness', []), ('a', 'Look', list(studio.LOOKS), 'Sharpness', ['0', '2', '5'])):
            with self.assertRaises(StudioError, msg=wrong):
                makers.test_runs(*wrong)


class TestTranslate(unittest.TestCase):
    def translate(self, text, language='German'):
        with mock.patch.object(translate, '_translate', side_effect=lambda text, *_: text.upper() + '.'):
            return translate.to_english(text, language, load=lambda progress: None)

    def test_names_choices_and_lines_are_kept(self):
        self.assertEqual(self.translate('ein hund'), 'EIN HUND')
        self.assertEqual(self.translate('@Maya im {roten|blauen} mantel'), '@Maya IM {ROTEN|BLAUEN} MANTEL')
        self.assertEqual(self.translate('eins\n\nzwei'), 'EINS\n\nZWEI')

    def test_a_name_the_translation_lost_is_added_again(self):
        with mock.patch.object(translate, '_translate', return_value='a woman in the rain'):
            self.assertEqual(translate.to_english('@Maya im regen', 'German', load=lambda _: None), 'a woman in the rain, @Maya')

    def test_english_stays_and_mistakes_are_explained(self):
        self.assertEqual(translate.to_english('A cat', 'English', load=None), 'A cat')
        for text, language in (('', 'German'), (None, 'German'), ('x', None), ('x', 'Klingon')):
            with self.assertRaises(StudioError):
                translate.to_english(text, language, load=None)


class TestSeamless(unittest.TestCase):
    """A picture repeats without edges when moving the input around the border only moves the output with it."""

    def difference(self, model, x, shift, scale, on):
        roll = lambda v, n: torch.roll(v, (n, n), (2, 3))
        with torch.no_grad(), seamless(on, model):
            return float((model(roll(x, shift)) - roll(model(x), shift * scale)).abs().max() / model(x).abs().max())

    def fill(self, model):
        torch.manual_seed(3)
        for parameter in model.parameters():
            torch.nn.init.normal_(parameter, 0, 0.05) if parameter.dim() < 2 else torch.nn.init.kaiming_normal_(parameter)
        return model.eval()

    def test_the_real_image_decoder(self):
        from ldm_patched.ldm.modules.diffusionmodules.model import Decoder
        decoder = self.fill(Decoder(ch=32, out_ch=3, ch_mult=(1, 2), num_res_blocks=1, attn_resolutions=[], in_channels=3, resolution=32, z_channels=4))
        x = torch.randn(1, 4, 16, 16)
        self.assertLess(self.difference(decoder, x, 3, 2, True), 1e-3)
        self.assertGreater(self.difference(decoder, x, 3, 2, False), 0.05)

    def test_the_real_image_network(self):
        from ldm_patched.ldm.modules.diffusionmodules.openaimodel import UNetModel
        network = self.fill(UNetModel(image_size=16, in_channels=4, model_channels=32, out_channels=4, num_res_blocks=1, channel_mult=(1, 2),
                                      num_heads=2, use_spatial_transformer=True, context_dim=8, transformer_depth=[1, 1], transformer_depth_middle=1,
                                      transformer_depth_output=[1, 1, 1, 1], use_linear_in_transformer=True, dtype=torch.float32))
        model = lambda x: network(x, timesteps=torch.tensor([5.0]), context=torch.ones(1, 3, 8))
        x, roll = torch.randn(1, 4, 16, 16), lambda v: torch.roll(v, (4, 4), (2, 3))
        for on, compare in ((True, self.assertLess), (False, self.assertGreater)):
            with torch.no_grad(), seamless(on, network):
                compare(float((model(roll(x)) - roll(model(x))).abs().max() / model(x).abs().max()), 1e-3)

    def test_normal_pictures_are_normal_again_afterwards_even_after_an_error(self):
        layer = torch.nn.Conv2d(1, 1, 3, padding=1)
        holder = type('Vae', (), {'first_stage_model': torch.nn.Sequential(layer)})()
        with self.assertRaises(RuntimeError):
            with seamless(True, holder, None) as count:
                self.assertEqual((count, layer.padding_mode), (1, 'circular'))
                raise RuntimeError
        self.assertEqual(layer.padding_mode, 'zeros')
        with seamless(False, holder):
            self.assertEqual(layer.padding_mode, 'zeros')


if __name__ == '__main__':
    unittest.main()
