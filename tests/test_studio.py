import json
import os
import random
import tempfile
import unittest
import urllib.parse
import zipfile
from unittest import mock

import numpy as np
from PIL import Image

import modules.config
import modules.flags as flags
from modules import studio

NAMES = ['prompt', 'image_number', 'input_image_checkbox', 'current_tab', 'uov_method', 'uov_input_image', 'outpaint_selections',
         'inpaint_input_image', 'inpaint_additional_prompt', 'inpaint_mask_image',
         'mixing_image_prompt_and_vary_upscale', 'mixing_image_prompt_and_inpaint', 'inpaint_disable_initial_latent',
         'inpaint_engine', 'inpaint_strength', 'inpaint_respective_field', 'inpaint_advanced_masking_checkbox',
         'invert_mask_checkbox', 'inpaint_erode_or_dilate', 'ip_image', 'ip_stop', 'ip_weight', 'ip_type',
         'style_selections', 'enhance_input_image', 'enhance_checkbox', 'enhance_uov_method']
NAMES += [f'{name}_{slot}' for slot in range(1, 4) for name in ('ip_image', 'ip_stop', 'ip_weight', 'ip_type')]
NAMES += [f'enhance_{tab}_{field}' for tab in range(3) for field in studio.ENHANCE_FIELDS]
INDEX = {name: i for i, name in enumerate(NAMES)}


def make_args(**values):
    args = [f'original {name}' for name in NAMES]
    for name, value in values.items():
        args[INDEX[name]] = value
    return args


def picture(value=100, width=12, height=8):
    return np.full((height, width, 3), value, dtype=np.uint8)


def canvas(painted):
    mask = np.zeros((8, 12, 3), dtype=np.uint8)
    if painted:
        mask[2:4, 2:4] = 255
    return {'image': picture(), 'mask': mask}


def build(action=studio.VARIATIONS, option=None, image=None, batch=(), prompts=(), args=None, looks=()):
    args = args or make_args()
    return [dict(zip(NAMES, job)) for job in studio.build_jobs(args, INDEX, action, option, image, list(batch), list(prompts), list(looks))]


class TestBuildJobs(unittest.TestCase):
    def test_without_image_nothing_changes(self):
        for action in studio.ACTIONS:
            self.assertEqual(build(action), [dict(zip(NAMES, make_args()))])

    def test_input_list_is_not_modified(self):
        args = make_args()
        build(studio.UPSCALE, image=picture(), prompts=['a', 'b'], args=args)
        self.assertEqual(args, make_args())

    def test_variation_and_upscale(self):
        image = picture()
        for action, option, method in [(studio.VARIATIONS, 'Subtle', flags.subtle_variation),
                                       (studio.VARIATIONS, 'Strong', flags.strong_variation),
                                       (studio.UPSCALE, '1.5x', flags.upscale_15), (studio.UPSCALE, '2x', flags.upscale_2),
                                       (studio.UPSCALE, '2x fast', flags.upscale_fast)]:
            job, = build(action, option, image)
            self.assertEqual((job['current_tab'], job['uov_method']), ('uov', method))
            self.assertIs(job['input_image_checkbox'], True)
            self.assertIs(job['uov_input_image'], image)

    def test_only_upscale_ignores_the_image_number(self):
        for action in (studio.VARIATIONS, studio.REFERENCE, studio.EXTEND, studio.UPSCALE):
            job, = build(action, image=picture(), args=make_args(image_number=4))
            self.assertEqual(job['image_number'], 1 if action == studio.UPSCALE else 4)

    def test_option_left_over_from_another_action_uses_the_default(self):
        job, = build(studio.UPSCALE, 'Strong', picture())
        self.assertEqual(job['uov_method'], flags.upscale_2)

    def test_reference_uses_the_matching_strength(self):
        for option, kind in [('Look and content', flags.cn_ip), ('Outlines', flags.cn_canny), ('Depth and shape', flags.cn_cpds)]:
            job, = build(studio.REFERENCE, option, picture())
            self.assertEqual((job['current_tab'], job['ip_type']), ('ip', kind))
            self.assertEqual((job['ip_stop'], job['ip_weight']), flags.default_parameters[kind])

    def test_extend_adds_the_chosen_sides_only(self):
        job, = build(studio.EXTEND, 'Left and right', picture())
        self.assertEqual((job['current_tab'], job['outpaint_selections']), ('inpaint', ['Left', 'Right']))
        self.assertFalse(job['inpaint_input_image']['mask'].any())

    def test_new_background_changes_the_background_and_keeps_the_subject(self):
        subject = np.zeros((8, 12, 3), dtype=np.uint8)
        subject[2:6, 3:9] = 255
        with mock.patch.object(studio, 'subject_mask', return_value=subject):
            job, = build(studio.BACKGROUND, None, picture())
        self.assertIs(job['inpaint_advanced_masking_checkbox'], True)
        self.assertIs(job['invert_mask_checkbox'], True)
        changed = 255 - np.maximum(job['inpaint_input_image']['mask'], job['inpaint_mask_image'])  # what the worker does
        self.assertTrue((changed[2:6, 3:9] == 0).all())
        self.assertTrue((changed[0] == 255).all())

    def test_edit_needs_a_painted_area(self):
        with self.assertRaises(studio.StudioError):
            build(studio.EDIT, image=picture(), args=make_args(inpaint_input_image=canvas(False)))
        with self.assertRaises(studio.StudioError):
            build(studio.EDIT, image=picture(), args=make_args(inpaint_input_image=None))

        painted = canvas(True)
        job, = build(studio.EDIT, image=picture(), args=make_args(inpaint_input_image=painted))
        self.assertEqual(job['current_tab'], 'inpaint')
        self.assertIs(job['inpaint_input_image'], painted)

    def test_edit_rejects_many_images(self):
        with self.assertRaises(studio.StudioError):
            build(studio.EDIT, batch=[picture(), picture()], args=make_args(inpaint_input_image=canvas(True)))

    def test_unknown_action_is_rejected(self):
        with self.assertRaises(studio.StudioError):
            build('nonsense', image=picture())
        with self.assertRaises(studio.StudioError):
            build(None, image=picture())

    def test_run_limit(self):
        self.assertEqual(len(build(prompts=['x'] * studio.MAX_JOBS)), studio.MAX_JOBS)
        with self.assertRaises(studio.StudioError):
            build(prompts=['x'] * (studio.MAX_JOBS + 1))

    def test_every_image_runs_once_with_every_prompt(self):
        rng = random.Random(7)
        for _ in range(200):
            images = [picture(i) for i in range(rng.randint(1, 6))]
            prompts = [f'prompt {i}' for i in range(rng.randint(1, 6))]
            jobs = build(studio.UPSCALE, '2x', batch=images, prompts=prompts)
            expected = [(i, p) for i in range(len(images)) for p in prompts]
            self.assertEqual([(int(j['uov_input_image'][0, 0, 0]), j['prompt']) for j in jobs], expected)


class TestNewActions(unittest.TestCase):
    def test_erase_ignores_prompt_queue_and_looks(self):
        painted = canvas(True)
        job, = build(studio.ERASE, image=picture(), prompts=['a cat', 'a dog'], looks=['Anime', 'Photo'],
                     args=make_args(inpaint_input_image=painted))
        self.assertNotIn('cat', job['prompt'])
        self.assertEqual((job['current_tab'], job['style_selections'], job['outpaint_selections']), ('inpaint', [], []))
        self.assertIs(job['inpaint_input_image'], painted)
        with self.assertRaises(studio.StudioError):
            build(studio.ERASE, image=picture(), args=make_args(inpaint_input_image=canvas(False)))

    def test_fix_turns_on_exactly_the_chosen_parts(self):
        for option, parts in [('Face and hands', ['face', 'hand']), ('Face', ['face']), ('Hands', ['hand'])]:
            image = picture()
            job, = build(studio.FIX, option, image, prompts=['old sailor'])
            self.assertEqual((job['current_tab'], job['enhance_checkbox'], job['image_number']), ('enhance', True, 1))
            self.assertIs(job['enhance_input_image'], image)
            enabled = [tab for tab in range(3) if job[f'enhance_{tab}_enabled'] is True]
            self.assertEqual([job[f'enhance_{tab}_find'] for tab in enabled], parts)
            for tab in enabled:
                self.assertTrue(job[f'enhance_{tab}_prompt'].startswith('old sailor, '))

    def test_blend_uses_every_image_in_one_run(self):
        images = [picture(i) for i in range(4)]
        for count in (2, 3, 4):
            job, = build(studio.BLEND, image=images[0], batch=images[1:count])
            slots = [job['ip_image' + suffix] for suffix in ('', '_1', '_2', '_3')]
            for slot, image in zip(slots, images[:count] + [None] * (4 - count)):
                self.assertIs(slot, image)
            self.assertEqual(job['current_tab'], 'ip')

    def test_blend_needs_two_to_four_images(self):
        for image, batch in [(picture(), []), (None, [picture()]), (picture(), [picture()] * 4)]:
            with self.assertRaises(studio.StudioError):
                build(studio.BLEND, image=image, batch=batch)

    def test_looks_are_compared_with_one_picture_each_and_the_same_seed(self):
        looks = ['Anime', 'Photo', 'Natural']
        jobs = build(looks=looks, prompts=['a', 'b'])
        self.assertEqual([(j['style_selections'], j['prompt']) for j in jobs],
                         [(studio.look_styles(look), prompt) for look in looks for prompt in 'ab'])
        self.assertEqual({j['image_number'] for j in jobs}, {1})
        with self.assertRaises(studio.StudioError):
            build(looks=list(studio.LOOKS), prompts=['a', 'b', 'c'])


class TestPromptMixer(unittest.TestCase):
    def test_every_combination_is_written_out_once(self):
        self.assertEqual(studio.mix_prompt('a {red|blue} car {at dawn|at night}'), {
            'a red car at dawn': 'red · at dawn', 'a red car at night': 'red · at night',
            'a blue car at dawn': 'blue · at dawn', 'a blue car at night': 'blue · at night'})

    def test_words_can_be_left_out(self):
        self.assertEqual(studio.mix_prompt('a cat {|with a hat}, photo'), {'a cat, photo': 'without', 'a cat with a hat, photo': 'with a hat'})
        self.assertEqual(list(studio.mix_prompt('{red|red| red } car')), ['red car'])

    def test_a_prompt_without_choices_stays_exactly_as_it_is(self):
        for prompt in ('', 'a  cat ,\n(big:1.2) [[a, b]]', '{one}', '{}', 'a | b', '} | {', '{{x}}'):
            self.assertEqual(studio.mix_prompt(prompt), {prompt: prompt})

    def test_against_a_slow_and_simple_version(self):
        def slow(text):
            start = text.find('{')
            if start < 0:
                return [text]
            end = text.index('}', start)
            return [x for word in text[start + 1:end].split('|') for x in slow(text[:start] + word + text[end + 1:])]

        rng = random.Random(9)
        for _ in range(200):
            groups = ['{' + '|'.join(rng.sample('abcdefgh', rng.randint(2, 4))) + '}' for _ in range(rng.randint(1, 2))]
            text = ' x '.join(['start'] + groups + ['end'])
            self.assertEqual(list(studio.mix_prompt(text)), slow(text))

    def test_the_limit_is_checked_before_anything_is_written_out(self):
        with self.assertRaises(studio.StudioError):
            studio.mix_prompt(' '.join(['{a|b|c|d|e|f|g|h}'] * 12))

    def test_one_picture_with_the_same_seed_for_every_combination(self):
        jobs = build(args=make_args(prompt='a {red|blue} car', image_number=4))
        self.assertEqual([(j['prompt'], j['image_number']) for j in jobs], [('a red car', 1), ('a blue car', 1)])
        jobs = build(prompts=['a {red|blue} car', 'a dog'], args=make_args(image_number=4))
        self.assertEqual([(j['prompt'], j['image_number']) for j in jobs], [('a red car', 1), ('a blue car', 1), ('a dog', 4)])

    def test_captions_name_the_choice(self):
        jobs = studio.build_jobs(make_args(prompt='a {red|blue} car'), INDEX, studio.VARIATIONS, None, None, [], [], [])
        self.assertEqual([studio.job_label(job, INDEX, ['a {red|blue} car'], []) for job in jobs], ['red', 'blue'])
        self.assertIsNone(studio.job_label(make_args(prompt='a dog'), INDEX, ['a dog'], []))


class TestLooksAndPrompts(unittest.TestCase):
    def test_every_look_has_real_styles_and_a_picture(self):
        from modules.sdxl_styles import legal_style_names
        for name in studio.LOOKS:
            self.assertLessEqual(set(studio.look_styles(name)), set(legal_style_names), name)
            self.assertTrue(os.path.exists(os.path.join('sdxl_styles', 'samples', studio.look_sample(name))), name)
            self.assertEqual(studio.look_name(reversed(studio.look_styles(name))), name)
        self.assertIsNone(studio.look_name(['SAI Origami']))
        self.assertIsNone(studio.look_name(None))

    def test_every_starter_uses_an_existing_look(self):
        self.assertLessEqual({look for look, _ in studio.EXAMPLE_PROMPTS}, set(studio.LOOKS))

    def test_builder_never_changes_the_users_words(self):
        rng = random.Random(3)
        words = ['a cat', ' red,blue', '(big:1.2)', '猫', ' [[a, b]]', "it's", 'closeup', '__color__']
        phrases = [p for group in studio.BUILDER.values() for p in group]
        for _ in range(300):
            own = ','.join(rng.sample(words, rng.randint(1, 5)))
            first, second = [rng.sample(phrases, rng.randint(0, 6)) for _ in range(2)]
            built = studio.build_prompt(own, first)
            self.assertTrue(built.startswith(own))
            self.assertEqual(built[len(own):], ''.join(f', {p}' for p in first))
            self.assertEqual(studio.build_prompt(built, second), studio.build_prompt(own, second))  # choices are replaced
            self.assertEqual(studio.build_prompt(built), own)  # and can all be taken back

    def test_builder_without_a_prompt(self):
        self.assertEqual(studio.build_prompt(None, ['close-up'], None, ['peaceful']), 'close-up, peaceful')
        self.assertEqual(studio.build_prompt('', []), '')

    def test_avoid_list(self):
        self.assertEqual(studio.build_negative_prompt('my own', ['Blur']), 'my own, blurry, out of focus')
        self.assertEqual(studio.build_negative_prompt('my own, blurry, out of focus', []), 'my own')

    def test_surprise_varies(self):
        self.assertGreater(len({studio.surprise_prompt() for _ in range(50)}), 20)

    def test_size_names(self):
        for name in studio.size_choices():
            self.assertEqual(studio.size_name(modules.config.add_ratio(studio.SIZE_PRESETS[name])), name)
        self.assertIsNone(studio.size_name('something else'))


class TestInputs(unittest.TestCase):
    def test_prompt_queue(self):
        self.assertEqual(studio.parse_prompt_queue(None), [])
        self.assertEqual(studio.parse_prompt_queue(' \n\n\t'), [])
        self.assertEqual(studio.parse_prompt_queue(' a cat \r\n\n ein Hündchen, 猫 '), ['a cat', 'ein Hündchen, 猫'])

    def test_unreadable_files_are_named_and_skipped(self):
        with tempfile.TemporaryDirectory() as folder:
            good, bad = os.path.join(folder, 'good.png'), os.path.join(folder, 'bad.png')
            Image.new('RGBA', (5, 4), (1, 2, 3, 0)).save(good)
            with open(bad, 'w') as file:
                file.write('not an image')
            images, failed = studio.load_images([bad, good, os.path.join(folder, 'missing.png')])
        self.assertEqual([image.shape for image in images], [(4, 5, 3)])
        self.assertEqual(failed, ['bad.png', 'missing.png'])
        self.assertEqual(studio.load_images(None), ([], []))

    def test_every_offered_size_exists(self):
        self.assertEqual(len(studio.size_choices()), len(studio.SIZE_PRESETS))

    def test_improve_needs_a_prompt(self):
        for empty in (None, '', '   '):
            with self.assertRaises(studio.StudioError):
                studio.improve_prompt(empty, 1)


class TestHistory(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = os.path.join(self.temp.name, 'outputs')
        patch = mock.patch.object(modules.config, 'temp_path', os.path.join(self.temp.name, 'cache'))
        patch.start()
        self.addCleanup(patch.stop)

    def add(self, name):
        path = os.path.join(self.root, name[:10], name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        Image.new('RGB', (600, 400)).save(path)
        return path

    def log(self, entries, folder):
        items = ''
        for name, settings in entries:
            quoted = urllib.parse.quote(json.dumps(settings), safe='')
            items += f'<div id="{name.replace(".", "_")}" class="image-container"><button onclick="to_clipboard(\'{quoted}\')">'
        with open(os.path.join(self.root, folder, 'log.html'), 'w', encoding='utf-8') as file:
            file.write(items)

    def test_missing_or_empty_folder(self):
        self.assertEqual(studio.history_page(self.root, 0), ([], [], 0, 1))

    def test_pages_show_every_image_once_newest_first(self):
        names = [f'2026-12-{day:02d}_10-00-{second:02d}_1234.png' for day in range(1, 10) for second in range(10)]
        for name in random.Random(1).sample(names, len(names)):
            self.add(name)
        seen, page = [], 0
        while True:
            paths, thumbnails, current, pages = studio.history_page(self.root, page)
            self.assertEqual(len(paths), len(thumbnails))
            seen += [os.path.basename(path) for path in paths]
            page += 1
            if page == pages:
                break
        self.assertEqual(seen, sorted(names, reverse=True))
        self.assertEqual(studio.history_page(self.root, -5)[2], 0)
        self.assertEqual(studio.history_page(self.root, 999)[2], pages - 1)

    def test_broken_image_does_not_shift_the_others(self):
        good = self.add('2026-12-01_10-00-00_1111.png')
        broken = self.add('2026-12-01_10-00-01_2222.png')
        with open(broken, 'w') as file:
            file.write('broken')
        paths, thumbnails, _, _ = studio.history_page(self.root, 0)
        self.assertEqual(paths, [good])
        self.assertLessEqual(max(Image.open(thumbnails[0]).size), 384)

    def test_settings_belong_to_the_right_image(self):
        first, second, third = [self.add(f'2026-12-01_10-00-0{i}_1111.png') for i in range(3)]
        tricky = {'prompt': "it's a \"test\" </div> ) ' 猫", 'seed': '5'}
        self.log([(os.path.basename(first), {'prompt': 'one'}), (os.path.basename(second), tricky)], '2026-12-01')
        self.assertEqual(studio.saved_settings(first), {'prompt': 'one'})
        self.assertEqual(studio.saved_settings(second), tricky)
        self.assertIsNone(studio.saved_settings(third))
        self.assertIn('No saved settings', studio.describe_settings(None))
        self.assertIn('Seed: 5', studio.describe_settings(tricky))
        text = studio.describe_settings({'prompt': 'a cat', 'styles': "['Fooocus V2', 'Fooocus Sharp']", 'resolution': '(1152, 896)'})
        self.assertEqual(text, 'a cat\nStyles: Fooocus V2, Fooocus Sharp\nSize: 1152 × 896')


    def test_search_needs_every_word_and_ignores_case(self):
        a, b, c = [self.add(f'2026-12-0{i}_10-00-00_1111.png') for i in (1, 2, 3)]
        self.log([(os.path.basename(a), {'prompt': 'A Red Fox', 'styles': "['SAI Anime']"})], '2026-12-01')
        self.log([(os.path.basename(b), {'prompt': 'a red car'})], '2026-12-02')
        for query, expected in [('red', [b, a]), ('FOX red', [a]), ('anime', [a]), ('2026-12-03', [c]), ('blue', []),
                                ('  ', [c, b, a]), (None, [c, b, a])]:
            self.assertEqual(studio.find_outputs(self.root, query), expected, query)

    def test_favourites(self):
        a, b = self.add('2026-12-01_10-00-00_1111.png'), self.add('2026-12-02_10-00-00_1111.png')
        self.assertIs(studio.toggle_favourite(self.root, a), True)
        self.assertEqual(studio.find_outputs(self.root, '', True), [a])
        self.assertIs(studio.toggle_favourite(self.root, a), False)
        self.assertEqual(studio.find_outputs(self.root, '', True), [])
        self.assertEqual(studio.list_outputs(self.root), [b, a])

    def test_deleted_image_leaves_the_history_and_can_come_back(self):
        a, b = self.add('2026-12-01_10-00-00_1111.png'), self.add('2026-12-02_10-00-00_1111.png')
        with open(a, 'rb') as file:
            content = file.read()
        trashed = studio.trash_output(self.root, a)
        self.assertEqual(studio.list_outputs(self.root), [b])
        self.assertEqual(studio.restore_output(self.root, trashed), a)
        with open(a, 'rb') as file:
            self.assertEqual(file.read(), content)
        self.assertEqual(studio.list_outputs(self.root), [b, a])

    def test_only_saved_images_can_be_deleted_or_marked(self):
        self.add('2026-12-01_10-00-00_1111.png')
        outside = os.path.join(self.temp.name, 'private.png')
        Image.new('RGB', (4, 4)).save(outside)
        for path in (outside, os.path.join(self.root, '..', 'private.png'), os.path.join(self.root, 'studio', 'library.json')):
            for change in (studio.trash_output, studio.toggle_favourite):
                with self.assertRaises(studio.StudioError):
                    change(self.root, path)
        self.assertTrue(os.path.exists(outside))
        with self.assertRaises(studio.StudioError):
            studio.trash_output(self.root, os.path.join(self.root, '2026-12-01', 'gone.png'))

    def test_saved_prompts(self):
        self.assertEqual({key: list(value) for key, value in studio.read_library(self.root).items()},
                         {key: [] for key in ('prompts', 'favourites', 'albums', 'notes', 'looks', 'models', 'language', 'project')})
        studio.save_prompt(self.root, ' one ')
        studio.save_prompt(self.root, 'zwei 猫')
        self.assertEqual(studio.save_prompt(self.root, 'one'), ['one', 'zwei 猫'])
        self.assertEqual(studio.delete_prompt(self.root, 'one'), ['zwei 猫'])
        self.assertEqual(studio.read_library(self.root)['prompts'], ['zwei 猫'])
        for change in (studio.save_prompt, studio.delete_prompt):
            with self.assertRaises(studio.StudioError):
                change(self.root, '')

    def test_damaged_library_is_kept_and_does_not_stop_the_app(self):
        folder = os.path.join(self.root, 'studio')
        os.makedirs(folder)
        for damaged in ('{"prompts": ["precious', '[]', '{"prompts": 5, "favourites": []}', '{"albums": ["x"]}', 'null'):
            with open(os.path.join(folder, 'library.json'), 'w') as file:
                file.write(damaged)
            self.assertEqual(studio.save_prompt(self.root, 'new'), ['new'])
            kept = [name for name in os.listdir(folder) if 'damaged' in name]
            self.assertEqual(open(os.path.join(folder, kept[0])).read(), damaged)
            os.remove(os.path.join(folder, kept[0]))

    def test_a_library_from_before_albums_still_opens(self):
        os.makedirs(os.path.join(self.root, 'studio'))
        with open(os.path.join(self.root, 'studio', 'library.json'), 'w') as file:
            file.write('{"prompts": ["old"], "favourites": ["x.png"]}')
        library = studio.read_library(self.root)
        self.assertEqual((library['prompts'], library['favourites'], library['albums']), (['old'], ['x.png'], {}))

    def test_albums(self):
        a, b, c = (self.add(f'2026-12-0{i}_10-00-00_1111.png') for i in (1, 2, 3))
        album = lambda name: studio.find_outputs(self.root, album=studio.read_library(self.root)['albums'][name])
        self.assertEqual(studio.add_to_album(self.root, ' Summer  trip ', [a, b]), 2)
        self.assertEqual(studio.add_to_album(self.root, 'Summer trip', [b, c]), 3)  # nothing is in there twice
        studio.add_to_album(self.root, 'Cats', [a])
        self.assertEqual((album('Summer trip'), album('Cats')), ([c, b, a], [a]))
        studio.remove_from_album(self.root, 'Summer trip', [b])
        self.assertEqual(album('Summer trip'), [c, a])
        studio.remove_from_album(self.root, 'Cats', [a])
        studio.delete_album(self.root, 'Summer trip')
        self.assertEqual((studio.read_library(self.root)['albums'], studio.list_outputs(self.root)), ({}, [c, b, a]))  # no picture is lost

    def test_albums_refuse_what_they_cannot_hold(self):
        path, outside = self.add('2026-12-01_10-00-00_1111.png'), os.path.join(self.temp.name, 'private.png')
        Image.new('RGB', (4, 4)).save(outside)
        for name, paths in (('', [path]), (None, [path]), (studio.ALL_PICTURES, [path]), (studio.PROJECT_ALBUM + 'x', [path]), ('A', []), ('A', [outside])):
            with self.assertRaises(studio.StudioError, msg=(name, paths)):
                studio.add_to_album(self.root, name, paths)
        for change in (lambda: studio.remove_from_album(self.root, 'A', [path]), lambda: studio.delete_album(self.root, 'A')):
            with self.assertRaises(studio.StudioError):
                change()
        self.assertEqual(studio.read_library(self.root)['albums'], {})

    def test_notes_can_be_searched(self):
        a, b = self.add('2026-12-01_10-00-00_1111.png'), self.add('2026-12-02_10-00-00_1111.png')
        studio.save_note(self.root, a, ' Für Oma, printed ')
        self.assertEqual(studio.read_library(self.root)['notes'], {'2026-12-01/2026-12-01_10-00-00_1111.png': 'Für Oma, printed'})
        self.assertEqual(studio.find_outputs(self.root, 'oma PRINTED'), [a])
        studio.save_note(self.root, a, '')
        self.assertEqual((studio.find_outputs(self.root, 'oma'), studio.read_library(self.root)['notes']), ([], {}))

    def test_own_looks_keep_the_settings_but_not_the_prompt(self):
        path = self.add('2026-12-01_10-00-00_1111.png')
        self.log([(os.path.basename(path), {'Prompt': 'secret cat', 'prompt': 'secret cat', 'styles': "['Fooocus V2']", 'seed': '5', 'sharpness': 3,
                                            'base_model': 'm.safetensors', 'lora_combined_1': 'x : 0.5', 'resolution': '(1, 2)'})], '2026-12-01')
        with self.assertRaises(studio.StudioError):
            studio.save_look(self.root, '', path)
        with self.assertRaises(studio.StudioError):
            studio.save_look(self.root, 'Anime', path)  # built in
        for _ in range(2):  # the same name again replaces it
            looks = studio.save_look(self.root, ' My  look ', path)
        self.assertEqual([x['name'] for x in looks], ['My look'])
        look = studio.own_look(self.root, 'My look')
        self.assertEqual(look['settings'], {'styles': "['Fooocus V2']", 'sharpness': '3', 'base_model': 'm.safetensors', 'lora_combined_1': 'x : 0.5'})
        with Image.open(os.path.join(self.root, look['picture'])) as card:
            self.assertEqual(card.size, (256, 256))
        self.assertEqual(studio.list_outputs(self.root), [path])  # the card is not part of the history
        self.assertEqual(studio.delete_look(self.root, 'My look'), [])
        with self.assertRaises(studio.StudioError):
            studio.own_look(self.root, 'My look')

    def test_zip_holds_the_original_files(self):
        paths = [self.add(f'2026-12-0{i}_10-00-00_1111.png') for i in (1, 2)]
        with zipfile.ZipFile(studio.zip_images(paths)) as archive:
            self.assertEqual(sorted(archive.namelist()), [os.path.basename(path) for path in paths])
            with open(paths[0], 'rb') as file:
                self.assertEqual(archive.read(os.path.basename(paths[0])), file.read())
        with self.assertRaises(studio.StudioError):
            studio.zip_images([])

    def test_contact_sheet(self):
        paths = [self.add(f'2026-12-0{i}_10-00-00_1111.png') for i in range(1, 6)]
        self.assertEqual(studio.frame_numbers(self.root), {path: i for i, path in enumerate(paths, start=1)})
        with Image.open(studio.contact_sheet(self.root, paths, cell=96)) as sheet:
            self.assertGreater(sheet.width, sheet.height)  # five images: three columns, two rows
        with self.assertRaises(studio.StudioError):
            studio.contact_sheet(self.root, [])

    def test_start_page_and_preview_escape_text(self):
        path = self.add('2026-12-01_10-00-00_1111.png')
        page = studio.picture_html(path, '<script>alert("x")</script>')
        self.assertNotIn('<script>', page)
        self.assertIn('600 × 400', page)
        self.assertEqual(studio.start_html('samples/').count('class="frame"'), len(studio.LOOKS))


class TestCompare(unittest.TestCase):
    def test_slider_only_when_shapes_match(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'after.png')
            Image.new('RGB', (24, 16)).save(path)
            self.assertIn('type="range"', studio.compare_html(picture(), path))
            Image.new('RGB', (40, 16)).save(path)
            self.assertNotIn('type="range"', studio.compare_html(picture(), path))


if __name__ == '__main__':
    unittest.main()
