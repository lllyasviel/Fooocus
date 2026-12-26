import os
import tempfile
import threading
import types
import unittest

import numpy as np
from PIL import Image

import modules.flags as flags
from modules import projects
from modules.studio import StudioError


def picture(value=90, width=60, height=40):
    return np.full((height, width, 3), value, dtype=np.uint8)


def middle_only(image):
    """Stand-in for the background remover: keeps the middle."""
    cut = np.dstack([image, np.zeros(image.shape[:2], np.uint8)])
    cut[10:30, 20:40, 3] = 255
    return cut


def task(checked=False, tab='uov'):
    return types.SimpleNamespace(input_image_checkbox=checked, current_tab=tab, cn_tasks={x: [] for x in flags.ip_list},
                                 mixing_image_prompt_and_vary_upscale=False, mixing_image_prompt_and_inpaint=False)


class ProjectCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = folder.name
        self.id = projects.create(self.root, ' My  story ')['id']

    def add(self, name, kind=projects.CHARACTER, about='', image=None, always=False, member=None):
        return projects.save_member(self.root, self.id, member, kind, name, about, image, always, middle_only)

    @property
    def project(self):
        return projects.load(self.root, self.id)


class TestProjects(ProjectCase):
    def test_create_open_delete_and_bring_back(self):
        self.assertEqual(self.project['name'], 'My story')
        self.add('Maya', about='a woman with red hair')
        trashed = projects.delete(self.root, self.id)
        self.assertEqual(projects.all_projects(self.root), [])
        with self.assertRaises(StudioError):
            projects.load(self.root, self.id)
        self.assertEqual(projects.restore(self.root, trashed), self.id)
        self.assertEqual(self.project['cast'][0]['name'], 'Maya')

    def test_ids_from_the_page_cannot_leave_the_folder(self):
        for bad in ('', None, '..', '../../x', 'ABCDEFABCDEF', self.id + '/..', '0' * 11):
            for use in (projects.load, projects.delete):
                with self.assertRaises(StudioError, msg=bad):
                    use(self.root, bad)

    def test_a_damaged_project_does_not_hide_the_others(self):
        other = projects.create(self.root, 'Other')['id']
        with open(os.path.join(self.root, 'studio', 'projects', other, 'project.json'), 'w') as file:
            file.write('{broken')
        self.assertEqual([x['id'] for x in projects.all_projects(self.root)], [self.id])

    def test_names_are_unique(self):
        with self.assertRaises(StudioError):
            projects.create(self.root, 'my STORY')
        other = projects.create(self.root, 'Other')['id']
        with self.assertRaises(StudioError):
            projects.rename(self.root, other, 'My story')
        projects.rename(self.root, self.id, 'MY story')  # its own name in other letters is fine
        self.assertEqual(projects.by_name(self.root, 'my story')['id'], self.id)

    def test_pictures_outside_the_outputs_are_not_remembered(self):
        projects.add_pictures(self.root, self.id, [os.path.join(self.root, '..', 'x.png'), os.path.join(self.root, 'a', 'y.png')])
        self.assertEqual(self.project['pictures'], ['a/y.png'])

    def test_newest_project_comes_first(self):
        other = projects.create(self.root, 'Other')['id']
        projects.change(self.root, self.id, lambda p: p.update(notes='x'))
        self.assertEqual([x['id'] for x in projects.all_projects(self.root)], [self.id, other])

    def test_members_need_a_name_and_something_to_go_by(self):
        for name, about, image in (('', 'x', None), ('@|', 'x', None), ('Maya', '', None), ('Maya', '  ', None)):
            with self.assertRaises(StudioError):
                self.add(name, about=about, image=image)
        self.add('Maya', about='x')
        with self.assertRaises(StudioError):
            self.add('maya', about='someone else')

    def test_changing_a_member_keeps_the_place_and_replaces_the_picture(self):
        first, _ = self.add('Maya', image=picture()), self.add('Tom', about='x')
        old = projects.file_of(self.root, self.project, self.project['cast'][0])
        self.assertEqual(self.add('Maya B', image=picture(200), member=first), first)
        self.assertEqual([x['name'] for x in self.project['cast']], ['Maya B', 'Tom'])
        self.assertNotEqual(projects.file_of(self.root, self.project, self.project['cast'][0]), old)
        self.assertFalse(os.path.exists(old))
        projects.remove_member(self.root, self.id, first)
        self.assertEqual([x['name'] for x in self.project['cast']], ['Tom'])

    def test_changes_at_the_same_time_are_all_kept(self):
        add = lambda i: projects.change(self.root, self.id, lambda p: p['pictures'].append(f'{i}.png'))
        threads = [threading.Thread(target=add, args=(i,)) for i in range(25)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(sorted(self.project['pictures']), sorted(f'{i}.png' for i in range(25)))


class TestPrompt(ProjectCase):
    def test_a_name_becomes_the_same_description_every_time(self):
        self.add('Maya', about='a woman with red hair and a green coat')
        self.add('Old Town', projects.PLACE, 'a narrow street with yellow houses')
        for prompt in ('@Maya walks in @Old Town', '@maya walks in @OLD TOWN'):
            text, used = projects.expand(self.project, prompt)
            self.assertEqual(text, 'a woman with red hair and a green coat walks in a narrow street with yellow houses')
            self.assertEqual([x['name'] for x in used], ['Maya', 'Old Town'])
        self.assertEqual(projects.expand(self.project, '@Maya and @Maya')[0], 'a woman with red hair and a green coat and Maya')

    def test_the_longest_name_wins(self):
        self.add('Old Town', projects.PLACE, 'STREET')
        self.add('Old Town Hall', projects.PLACE, 'HALL')
        self.assertEqual(projects.expand(self.project, 'in @Old Town Hall, not @Old Town')[0], 'in HALL, not STREET')

    def test_a_misspelled_name_is_reported_but_addresses_are_fine(self):
        self.add('Maya', about='x')
        with self.assertRaisesRegex(StudioError, '@Maja'):
            projects.expand(self.project, '@Maja walks')
        with self.assertRaisesRegex(StudioError, '@Mayas'):
            projects.expand(self.project, '@Mayas dog')
        self.assertEqual(projects.expand(self.project, 'a sign with me@maya.com')[0], 'a sign with me@maya.com')

    def test_always_members_join_without_being_named(self):
        self.add('Maya', about='a woman with red hair', always=True)
        self.add('Harbour', projects.PLACE, 'a small harbour', always=True)
        text, used = projects.expand(self.project, 'eating ice cream')
        self.assertEqual((text, len(used)), ('a woman with red hair, eating ice cream, a small harbour', 2))
        self.assertEqual(projects.expand(self.project, '@Maya runs')[0].count('red hair'), 1)

    def test_names_with_special_signs_are_plain_text(self):
        self.add('R2.D2 (old)', projects.THING, 'a robot')
        self.assertEqual(projects.expand(self.project, 'see @R2.D2 (old) now')[0], 'see a robot now')


class TestReferences(ProjectCase):
    def use(self, prompt='@Maya @Harbour @Boat'):
        self.add('Maya', image=picture())
        self.add('Harbour', projects.PLACE, image=picture())
        self.add('Boat', projects.THING, image=picture())
        project = self.project
        return projects.references(self.root, project, projects.expand(project, prompt)[1])

    def test_face_clothes_place_and_thing_are_all_handed_over(self):
        self.assertEqual([x[0] for x in self.use()], [flags.cn_ip_face, flags.cn_ip, flags.cn_ip, flags.cn_ip])

    def test_people_lose_their_old_background_and_places_keep_theirs(self):
        _, body, place, _ = self.use()
        self.assertEqual(body[1].shape[0], body[1].shape[1])  # square
        self.assertEqual(tuple(body[1][0, 0]), (128, 128, 128))
        self.assertEqual(place[1].shape, (40, 60, 3))
        self.assertEqual(tuple(place[1][0, 0]), (90, 90, 90))

    def test_closeness_changes_every_strength(self):
        normal = [x[3] for x in self.use()]
        projects.change(self.root, self.id, lambda p: p.update(closeness=50))
        project = self.project
        self.assertEqual([x[3] for x in projects.references(self.root, project, project['cast'])], [x / 2 for x in normal])

    def test_references_join_what_the_task_already_does(self):
        refs = [[flags.cn_ip, picture(), 0.5, 0.6]]
        plain, vary, paint, blend = task(), task(True, 'uov'), task(True, 'inpaint'), task(True, 'ip')
        plain.cn_tasks[flags.cn_canny].append('left over from the hidden tools')
        blend.cn_tasks[flags.cn_ip].append('chosen')
        for x in (plain, vary, paint, blend):
            projects.add_references(x, refs)
        self.assertEqual((plain.input_image_checkbox, plain.current_tab, plain.cn_tasks[flags.cn_canny]), (True, 'ip', []))
        self.assertEqual((vary.current_tab, vary.mixing_image_prompt_and_vary_upscale, vary.mixing_image_prompt_and_inpaint), ('uov', True, False))
        self.assertEqual((paint.current_tab, paint.mixing_image_prompt_and_vary_upscale, paint.mixing_image_prompt_and_inpaint), ('inpaint', False, True))
        self.assertEqual(len(blend.cn_tasks[flags.cn_ip]), 2)

    def test_no_references_change_nothing(self):
        plain = task()
        projects.add_references(plain, [])
        self.assertEqual(plain, task())

    def test_carrying_on_uses_the_chosen_picture_then_the_newest_that_exists(self):
        paths = [os.path.join(self.root, f'{i}.png') for i in range(3)]
        for path in paths:
            Image.fromarray(picture()).save(path)
        self.assertIsNone(projects.last_picture(self.root, self.project))
        projects.add_pictures(self.root, self.id, paths, {'prompt': 'p'})
        self.assertEqual(projects.last_picture(self.root, self.project), paths[2])
        projects.change(self.root, self.id, lambda p: p.update(follow='0.png'))
        self.assertEqual(projects.last_picture(self.root, self.project), paths[0])
        os.remove(paths[0])
        self.assertEqual(projects.last_picture(self.root, self.project), paths[2])
        projects.add_pictures(self.root, self.id, paths[1:2])
        self.assertEqual((self.project['follow'], self.project['settings'], self.project['pictures'][-1]), (None, {'prompt': 'p'}, '1.png'))

    def test_pages_escape_names(self):
        projects.change(self.root, self.id, lambda p: p.update(name='<script>x</script>'))
        self.add('Maya', about='x')
        projects.change(self.root, self.id, lambda p: p['cast'][0].update(name='"><img src=x>'))
        for page in (projects.cards_html(self.root, self.id), projects.cast_html(self.root, self.project), projects.mention_html(self.root, self.project)):
            self.assertNotIn('<script>', page)
            self.assertNotIn('<img src=x>', page)


class TestStories(unittest.TestCase):
    def test_reading_scenes(self):
        self.assertEqual(projects.parse_story(' a cat | Once \n\n| no scene\nb|"Hi | you"\nc '), [('a cat', 'Once'), ('b', '"Hi | you"'), ('c', '')])
        self.assertEqual(projects.parse_story(None), [])

    def test_every_scene_is_on_a_page(self):
        colors = [(25 * i + 5, 60, 200) for i in range(9)]
        for layout, pages in (('Comic page', 2), ('Picture book', 9), ('Storyboard', 2), ('Long strip', 1)):
            for title in ('', 'A very long title that does not fit on one line of the page at all'):
                sheets = projects.story_pages([Image.new('RGB', (120, 90), c) for c in colors], ['', 'words', '"speech"'] * 3, layout, title)
                self.assertEqual(len(sheets), pages, layout)
                seen = {c for sheet in sheets for _, c in sheet.getcolors(10 ** 7)}
                self.assertTrue(set(colors) <= seen, layout)
                if layout != 'Long strip':
                    self.assertEqual({x.size for x in sheets}, {(1654, 2339)})


if __name__ == '__main__':
    unittest.main()
