import os
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
from PIL import Image

import modules.config
import modules.flags as flags
from modules import makers, model_links, projects, studio, studio_run

NAMES = ['prompt', 'inpaint_additional_prompt', 'enhance_0_prompt', 'base_model']
INDEX = {name: i for i, name in enumerate(NAMES)}


def new_task(args):
    return types.SimpleNamespace(args=args, prepare=None, label=None, seamless=False, input_image_checkbox=False, current_tab='uov',
                                 cn_tasks={x: [] for x in flags.ip_list}, mixing_image_prompt_and_vary_upscale=False, mixing_image_prompt_and_inpaint=False)


class RunCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = os.path.join(folder.name, 'outputs')
        for patch in (mock.patch.object(modules.config, 'path_outputs', self.root), mock.patch.object(model_links, 'download', side_effect=model_links.LinkError('offline'))):
            patch.start()
            self.addCleanup(patch.stop)
        self.id = projects.create(self.root, 'Trip')['id']
        self.maya = projects.save_member(self.root, self.id, None, projects.CHARACTER, 'Maya', 'a woman with red hair', np.full((20, 20, 3), 50, np.uint8))

    @property
    def project(self):
        return projects.load(self.root, self.id)

    def picture(self, name, color='#336699', size=(64, 48)):
        path = os.path.join(self.root, '2026-12-01', name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        Image.new('RGB', size, color).save(path)
        return path

    def tasks(self, *prompts, **more):
        jobs = [[prompt, prompt, f'{prompt}, detailed face', 'a.safetensors'] for prompt in prompts]
        return studio_run.make_tasks(new_task, INDEX, jobs, [None] * len(jobs), self.root, **{'project': self.project} | more)


class TestTasks(RunCase):
    def test_names_are_written_out_wherever_the_prompt_is_used(self):
        task, = self.tasks('@Maya runs')
        self.assertEqual(task.args, ['a woman with red hair runs', 'a woman with red hair runs', 'a woman with red hair runs, detailed face', 'a.safetensors'])

    def test_other_values_are_never_touched(self):
        projects.change(self.root, self.id, lambda p: p['cast'][0].update(always=True))
        jobs = [['a', 'apple, a', '', 'a.safetensors']]
        task, = studio_run.make_tasks(new_task, INDEX, jobs, ['x'], self.root, self.project)
        self.assertEqual(task.args, ['a woman with red hair, a', 'apple, a', '', 'a.safetensors'])
        self.assertEqual(task.label, 'x')

    def test_without_a_project_nothing_is_added(self):
        task, = self.tasks('mail me@home @Maya', project=None)
        self.assertEqual((task.args[0], task.prepare), ('mail me@home @Maya', None))

    def test_a_wrong_name_is_reported_before_anything_starts(self):
        with self.assertRaises(studio.StudioError):
            self.tasks('@Maya runs', '@Tom runs')

    def test_references_join_when_the_task_starts_with_the_newest_version(self):
        task, = self.tasks('@Maya runs')
        self.assertEqual(sum(map(len, task.cn_tasks.values())), 0)  # nothing is held in memory while waiting
        projects.save_member(self.root, self.id, self.maya, projects.CHARACTER, 'Maya', 'x', np.full((20, 20, 3), 200, np.uint8))
        task.prepare(task, [])
        self.assertEqual((task.current_tab, task.cn_tasks[flags.cn_ip_face][0][0][0, 0, 0], len(task.cn_tasks[flags.cn_ip])), ('ip', 200, 1))

    def test_a_character_removed_while_waiting_does_not_stop_the_run(self):
        task, = self.tasks('@Maya runs')
        projects.remove_member(self.root, self.id, self.maya)
        task.prepare(task, [])
        self.assertFalse(task.input_image_checkbox)

    def test_upscaling_and_repairing_get_no_references(self):
        for action in (studio.UPSCALE, studio.FIX, studio.ERASE, studio.EXTEND):
            self.assertIsNone(self.tasks('@Maya', action=action, follow=True)[0].prepare, action)

    def test_carrying_on_goes_from_picture_to_picture(self):
        old, new = self.picture('old.png', '#000000'), self.picture('new.png', '#ffffff')
        projects.add_pictures(self.root, self.id, [old])
        shade = lambda task: [int(x[0][0, 0, 0]) for x in task.cn_tasks[flags.cn_ip]]
        first, second = self.tasks('a', 'b', follow=True)
        first.prepare(first, []), second.prepare(second, [new])
        self.assertEqual((shade(first), shade(second)), ([0], [255]))
        only_inside, = self.tasks('a', follow=True, follow_project=False)
        only_inside.prepare(only_inside, [])
        self.assertEqual(shade(only_inside), [])
        alone, = self.tasks('a', follow=True, project=None)
        alone.prepare(alone, [new])
        self.assertEqual(shade(alone), [255])


class TestFinish(RunCase):
    def test_pictures_and_pages_land_in_the_project(self):
        a, page = self.picture('a.png'), self.picture('page.png')
        finish = studio_run.finish_in_project(self.root, self.project, lambda results: [(page, 'Page'), ('book.pdf', None)])
        self.assertEqual(len(finish([('task', [a])])), 2)
        self.assertEqual(self.project['pictures'], ['2026-12-01/a.png', '2026-12-01/page.png'])
        self.assertEqual(projects.last_picture(self.root, self.project), a)  # the surroundings of a scene carry on, not a page with panels
        finish([])  # a new layout draws no scene again
        self.assertEqual(projects.last_picture(self.root, self.project), a)
        projects.change(self.root, self.project['id'], lambda p: p.update(follow='2026-12-01/page.png'))
        self.assertEqual(projects.last_picture(self.root, self.project), page)  # chosen on purpose
        self.assertEqual(studio_run.finish_in_project(self.root, None)([('task', [a])]), [])

    def test_designs_have_the_right_size_and_can_be_opened_again(self):
        words = makers.design_layers('Quote', 'Hello', 'World', '')
        (path, caption), = studio_run.finish_designs(self.root, 'Quote', words, [('task', [self.picture('a.png')])])
        with Image.open(path) as image:
            self.assertEqual((image.size, caption), (makers.TEMPLATES['Quote']['size'], 'Quote'))
        self.assertEqual([x['text'] for x in makers.load_design(self.root, path)[1]], ['', 'Hello', 'World'])

    def test_a_skipped_picture_leaves_its_place_empty(self):
        tasks = [object(), object(), object()]
        results = [(tasks[0], [self.picture('a.png', '#ff0000')]), (tasks[1], []), (tasks[2], [self.picture('b.png', '#0000ff')])]
        (path, _), = studio_run.finish_test(['a', 'b', 'c'], [''], tasks, results)
        with Image.open(path) as image:
            row = np.asarray(image.convert('RGB'))[image.height // 2 + 10]
        order = [i for i, color in enumerate([(255, 0, 0), (128, 128, 128), (0, 0, 255)]) if (row == color).all(axis=1).any()]
        first = [np.where((row == color).all(axis=1))[0][0] for color in [(255, 0, 0), (128, 128, 128), (0, 0, 255)]]
        self.assertEqual((order, first), ([0, 1, 2], sorted(first)))


class TestStory(RunCase):
    def draw(self, text, look='Ink', layout='Comic page', again=False, skip=()):
        project = self.project
        scenes, kept, drawn = studio_run.story_plan(self.root, project, text, look, again)
        tasks = [object() for _ in drawn]
        results = [(task, [] if scene in skip else [self.picture(f'{abs(hash((scene, look)))}.png')]) for scene, task in zip(drawn, tasks)]
        return drawn, studio_run.finish_story(self.root, project, 'My story', text, look, layout, scenes, kept, drawn, tasks, results)

    def test_only_changed_scenes_are_drawn_again(self):
        self.assertEqual(self.draw('one | A\ntwo\nthree')[0], ['one', 'two', 'three'])
        self.assertEqual(self.draw('three\none | "New words"\ntwo')[0], [])  # other order, other captions
        self.assertEqual(self.draw('one\nnew\nthree')[0], ['new'])
        self.assertEqual(self.draw('one\nnew', look='Anime')[0], ['one', 'new'])
        self.assertEqual(self.draw('one\nnew', look='Anime', again=True)[0], ['one', 'new'])

    def test_a_new_scene_carries_on_from_the_scene_before_it(self):
        self.draw('one\ntwo\nthree')
        scenes, kept, drawn = studio_run.story_plan(self.root, self.project, 'new\none\nother\nmore\nthree', 'Ink', False)
        self.assertEqual((drawn, studio_run.scene_before(scenes, kept, drawn)), (['new', 'other', 'more'], [None, kept['one'], None]))
        shade = lambda task: int(task.cn_tasks[flags.cn_ip][0][0][0, 0, 0])
        dark, light = self.picture('dark.png', '#000000'), self.picture('light.png', '#ffffff')
        task, = studio_run.make_tasks(new_task, INDEX, [['a', '', '', '']], [None], self.root, follow=True, before=[dark])
        task.prepare(task, [light])
        self.assertEqual(shade(task), 0)

    def test_a_skipped_or_deleted_scene_is_drawn_next_time(self):
        self.draw('one\ntwo', skip=['two'])
        self.assertEqual(studio_run.story_plan(self.root, self.project, 'one\ntwo', 'Ink', False)[2], ['two'])
        os.remove(os.path.join(self.root, self.project['story']['pictures']['one']))
        self.assertEqual(studio_run.story_plan(self.root, self.project, 'one\ntwo', 'Ink', False)[2], ['one', 'two'])

    def test_the_same_scene_twice_is_drawn_once(self):
        drawn, extra = self.draw('one\ntwo\none')
        self.assertEqual(drawn, ['one', 'two'])
        self.assertEqual([os.path.splitext(path)[1] for path, _ in extra], ['.png', '.pdf'])

    def test_books_and_strips(self):
        for layout, kinds in (('Picture book', ['.png', '.png', '.pdf']), ('Long strip', ['.png'])):
            _, extra = self.draw('one\ntwo', layout=layout)
            self.assertEqual([os.path.splitext(path)[1] for path, _ in extra], kinds)
            self.assertTrue(all(os.path.getsize(path) > 1000 for path, _ in extra))

    def test_mistakes(self):
        for text in ('', None, '| only words', '\n'.join(map(str, range(60)))):
            with self.assertRaises(studio.StudioError):
                studio_run.story_plan(self.root, None, text, 'Ink', False)


class TestSettingsSurvive(unittest.TestCase):
    def test_saved_settings_are_read_back_by_fooocus_itself(self):
        from modules.meta_parser import load_parameter_button_click
        loras = [(True, 'my lora.safetensors', 0.65), (False, 'None', 1.0)] + [(True, 'None', 1.0)] * (modules.config.default_max_lora_number - 2)
        values = dict(negative_prompt='blurry', performance_selection='Quality', guidance_scale=5.5, sharpness=3.0, base_model='m.safetensors', refiner_model='None',
                      refiner_switch=0.6, sampler_name='euler', scheduler_name='karras', vae_name=flags.default_vae, image_number=3,
                      aspect_ratios_selection=modules.config.add_ratio('1344*768'), style_selections=['Fooocus V2', "Artist's Style"])
        for i, lora in enumerate(loras):
            values |= {f'lora_{part}_{i}': x for part, x in zip(('enabled', 'model', 'weight'), lora)}
        index = {name: i for i, name in enumerate(values)}
        settings = studio.settings_from_args(list(values.values()), index, 'raw @Maya {a|b} prompt')
        loaded = load_parameter_button_click(settings, False, flags.inpaint_option_default)
        for expected in ('raw @Maya {a|b} prompt', 'blurry', 'Quality', 5.5, 3.0, 'm.safetensors', 0.6, 'euler', 'karras', 3,
                         modules.config.add_ratio('1344*768'), ['Fooocus V2', "Artist's Style"]):
            self.assertIn(expected, loaded)
        self.assertEqual([x for x in loaded[-3 * len(loras):]], [x for lora in loras for x in lora])


if __name__ == '__main__':
    unittest.main()
