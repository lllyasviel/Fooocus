"""Projects: characters, places and things that stay the same from picture to picture.

A project is one folder in <outputs>/studio/projects with a project.json and its reference pictures. Writing @Name in a
prompt puts in the saved description, and hands the reference pictures to the image prompt part of Fooocus.
"""
import html
import json
import os
import re
import threading
import time
import urllib.parse

import numpy as np
from PIL import Image, ImageOps

import modules.flags as flags
from modules.studio import StudioError, load_image, thumbnail

CHARACTER, PLACE, THING = 'Character', 'Place', 'Thing'
KINDS = [CHARACTER, PLACE, THING]
MAX_CAST = 30
# what is added to a description to draw a clean reference picture of it
PORTRAITS = {CHARACTER: 'full body, facing the camera, plain light grey background', PLACE: 'wide view, no people',
             THING: 'the whole object, plain light grey background'}
_ID = re.compile(r'[0-9a-f]{12}')
_lock = threading.RLock()


def _folder(root: str, project_id: str) -> str:
    if not _ID.fullmatch(project_id or ''):
        raise StudioError('Choose a project first.')
    return os.path.join(root, 'studio', 'projects', project_id)


def _new_id() -> str:
    return os.urandom(6).hex()


def _clean_name(name: str | None, what: str) -> str:
    name = ' '.join(re.sub(r'[@|{}<>"\']', ' ', name or '').split())[:40]
    if not name:
        raise StudioError(f'Give the {what} a name first.')
    return name


def load(root: str, project_id: str) -> dict:
    try:
        with open(os.path.join(_folder(root, project_id), 'project.json'), encoding='utf-8') as file:
            stored = json.load(file)
        return {'notes': '', 'cast': [], 'closeness': 100, 'settings': {}, 'pictures': [], 'composed': [], 'follow': None, 'story': {}} | stored
    except FileNotFoundError:
        raise StudioError('That project no longer exists.')
    except ValueError:
        raise StudioError('The file of this project is damaged.')


def save(root: str, project: dict) -> dict:
    folder = _folder(root, project['id'])
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, 'project.json')
    project['changed'] = time.time()
    with _lock:
        with open(path + '.new', 'w', encoding='utf-8') as file:
            json.dump(project, file, ensure_ascii=False, indent=1)
        os.replace(path + '.new', path)
    return project


def change(root: str, project_id: str, update) -> dict:
    """Loads, changes and saves in one go. A run that ends while you type must not undo your change."""
    with _lock:
        project = load(root, project_id)
        update(project)
        return save(root, project)


def all_projects(root: str) -> list[dict]:
    """Newest first. A damaged project is left out, its files stay."""
    base, projects = os.path.join(root, 'studio', 'projects'), []
    for name in os.listdir(base) if os.path.isdir(base) else []:
        if _ID.fullmatch(name):
            try:
                projects.append(load(root, name))
            except StudioError as e:
                print(f'[Projects] Skipped {name}: {e}')
    return sorted(projects, key=lambda x: x.get('changed', 0), reverse=True)


def by_name(root: str, name: str | None) -> dict | None:
    return next((x for x in all_projects(root) if x['name'].lower() == (name or '').lower()), None)


def create(root: str, name: str | None) -> dict:
    name = _clean_name(name, 'project')
    if by_name(root, name):
        raise StudioError(f'You already have a project called {name}.')
    return save(root, {'id': _new_id(), 'name': name, 'created': time.time(), 'cast': []})


def rename(root: str, project_id: str, name: str | None):
    name, other = _clean_name(name, 'project'), by_name(root, name)
    if other and other['id'] != project_id:
        raise StudioError(f'You already have a project called {other["name"]}.')
    change(root, project_id, lambda project: project.update(name=name))


def delete(root: str, project_id: str) -> str:
    """Moves the project to studio/trash. Its pictures stay in the history."""
    folder = _folder(root, project_id)
    if not os.path.isdir(folder):
        raise StudioError('That project no longer exists.')
    target = os.path.join(root, 'studio', 'trash', 'projects', f'{project_id}-{int(time.time())}')
    os.makedirs(os.path.dirname(target), exist_ok=True)
    os.replace(folder, target)
    return target


def restore(root: str, trashed: str) -> str:
    project_id = os.path.basename(trashed).partition('-')[0]
    os.replace(trashed, _folder(root, project_id))
    return project_id


# ---------- characters, places and things ----------

def member(project: dict, member_id: str | None) -> dict | None:
    return next((x for x in project['cast'] if x['id'] == member_id), None)


def _reference(image: np.ndarray, kind: str, cut_out) -> Image.Image:
    """What the image model gets to see. People and things go on plain grey, so their old surroundings do not come along."""
    picture = Image.fromarray(image).convert('RGB')
    if kind != PLACE and cut_out is not None:
        cut = Image.fromarray(cut_out(image)).convert('RGBA')
        box = cut.getchannel('A').point(lambda a: 255 * (a > 40)).getbbox()
        if box and (box[2] - box[0]) * (box[3] - box[1]) > 0.01 * cut.width * cut.height:
            cut = cut.crop(box)
            side = round(max(cut.size) * 1.08)  # square, because Fooocus squeezes references into a square
            sheet = Image.new('RGBA', (side, side), (128, 128, 128, 255))
            sheet.alpha_composite(cut, ((side - cut.width) // 2, (side - cut.height) // 2))
            picture = sheet.convert('RGB')
    picture.thumbnail((1024, 1024))
    return picture


def save_member(root: str, project_id: str, member_id: str | None, kind: str, name: str | None, about: str | None,
                image: np.ndarray | None, always: bool = False, cut_out=None) -> str:
    """Adds someone or something to the project, or changes it. Returns its id."""
    name, kind = _clean_name(name, 'new entry'), kind if kind in KINDS else CHARACTER
    folder, about = _folder(root, project_id), ' '.join((about or '').split())[:500]
    if image is None and not about:
        raise StudioError(f'Add a picture of {name} or describe it, so it can look the same every time.')
    project = load(root, project_id)
    if any(x['name'].lower() == name.lower() and x['id'] != member_id for x in project['cast']):
        raise StudioError(f'This project already has something called {name}.')
    if member(project, member_id) is None:
        if len(project['cast']) >= MAX_CAST:
            raise StudioError(f'A project can hold {MAX_CAST} characters, places and things.')
        member_id = _new_id()
    files = {'picture': None, 'reference': None}
    if image is not None:  # a new file name every time, so the browser does not show an old picture
        stamp = f'{member_id}-{int(time.time() * 1000)}'
        files = {'picture': f'{stamp}.png', 'reference': f'{stamp}-reference.png'}
        picture = Image.fromarray(image).convert('RGB')
        picture.thumbnail((1536, 1536))
        picture.save(os.path.join(folder, files['picture']))
        _reference(image, kind, cut_out).save(os.path.join(folder, files['reference']))

    def update(project):
        entry = {'id': member_id, 'kind': kind, 'name': name, 'about': about, 'always': bool(always)} | files
        old = member(project, member_id)
        if old is None:
            project['cast'].append(entry)
        else:
            project['cast'][project['cast'].index(old)] = entry

    old = member(project, member_id) or {}
    change(root, project_id, update)
    for which in ('picture', 'reference'):
        path = file_of(root, project, old, which)
        if path:
            os.remove(path)
    return member_id


def remove_member(root: str, project_id: str, member_id: str | None):
    def update(project):
        if member(project, member_id) is None:
            raise StudioError('Choose a character, place or thing first.')
        project['cast'] = [x for x in project['cast'] if x['id'] != member_id]

    change(root, project_id, update)


def file_of(root: str, project: dict, entry: dict, which: str = 'picture') -> str | None:
    name = entry.get(which)
    path = os.path.join(_folder(root, project['id']), os.path.basename(name)) if name else None
    return path if path and os.path.exists(path) else None


# ---------- using them in a prompt ----------

def _mentions(project: dict):
    names = sorted((x['name'] for x in project['cast']), key=len, reverse=True)  # "Old Town Hall" before "Old Town"
    return re.compile(r'(?<!\w)@(' + '|'.join(map(re.escape, names)) + r')(?!\w)', re.IGNORECASE) if names else None


def expand(project: dict, prompt: str) -> tuple[str, list[dict]]:
    """Replaces every @Name with its description. Returns the new prompt and who and what is in the picture."""
    pattern, by_name, used = _mentions(project), {x['name'].lower(): x for x in project['cast']}, []

    def describe(match):
        entry = by_name[match.group(1).lower()]
        if entry in used:
            return entry['name']
        used.append(entry)
        return entry['about'] or entry['name']

    text = pattern.sub(describe, prompt) if pattern else prompt
    unknown = re.search(r'(?<!\w)@(\w+)', pattern.sub('', prompt) if pattern else prompt)
    if unknown:
        raise StudioError(f'"{unknown.group(0)}" is not in the project "{project["name"]}". Add it under Projects, or remove the @.')
    for entry in project['cast']:
        if entry['always'] and entry not in used:
            used.append(entry)
            about = entry['about'] or entry['name']
            text = f'{about}, {text}'.rstrip(' ,') if entry['kind'] == CHARACTER else f'{text}, {about}'.lstrip(' ,')
    return text, used


def references(root: str, project: dict, used: list[dict]) -> list[list]:
    """The pictures for the worker, as [type, image, stop, weight]."""
    result, closeness = [], project['closeness'] / 100
    for entry in used:
        picture, reference = file_of(root, project, entry), file_of(root, project, entry, 'reference')
        if picture and entry['kind'] == CHARACTER:
            stop, weight = flags.default_parameters[flags.cn_ip_face]
            result.append([flags.cn_ip_face, load_image(picture), stop, weight * closeness])
        if reference:  # lighter for people: this one carries clothes and body, the face comes from the picture above
            stop, weight = {CHARACTER: (0.5, 0.4), PLACE: (0.5, 0.6), THING: (0.5, 0.55)}[entry['kind']]
            result.append([flags.cn_ip, load_image(reference), stop, weight * closeness])
    return result


def add_references(task, pictures: list[list]):
    """Adds reference pictures to a worker task, next to whatever it already does."""
    if not pictures:
        return
    if not task.input_image_checkbox:
        # nothing was chosen as input, so pictures left in the hidden image tools must not join in
        task.cn_tasks = {name: [] for name in task.cn_tasks}
        task.input_image_checkbox, task.current_tab = True, 'ip'
    elif task.current_tab == 'uov':
        task.mixing_image_prompt_and_vary_upscale = True
    elif task.current_tab == 'inpaint':
        task.mixing_image_prompt_and_inpaint = True
    for kind, image, stop, weight in pictures:
        task.cn_tasks[kind].append([image, stop, min(2.0, weight)])


def last_picture(root: str, project: dict) -> str | None:
    """The picture the next one carries on from: the chosen one, or else the newest that is not a page of several pictures."""
    for relative in filter(None, [project['follow']] + [x for x in project['pictures'][::-1] if x not in project['composed']]):
        path = os.path.join(root, relative)
        if os.path.exists(path):
            return path
    return None


def follow_reference(path: str) -> list[list]:
    """Carries surroundings, light and colours over, weak enough to let the next picture show something new."""
    return [[flags.cn_ip, load_image(path), 0.5, 0.45]]


def add_pictures(root: str, project_id: str, paths: list[str], settings: dict | None = None, composed: list[str] = ()):
    """`composed` are pages, grids and designs with words: they belong to the project, but no picture carries on from them."""
    root_path = os.path.realpath(root)

    def inside(paths):  # images that are not kept have no place here
        return [os.path.relpath(path, root_path).replace(os.sep, '/') for path in map(os.path.realpath, paths) if path.startswith(root_path + os.sep)]

    relative, pages = inside([*paths, *composed]), inside(composed)

    def update(project):
        project['pictures'] = [x for x in project['pictures'] if x not in relative] + relative
        project['composed'] = [x for x in project['composed'] if x not in pages] + pages
        project['follow'] = None  # carry on from the newest again
        if settings:
            project['settings'] = settings

    change(root, project_id, update)


def pictures(root: str, project: dict) -> list[str]:
    """Paths of the pictures that still exist, newest first."""
    paths = [os.path.join(root, x) for x in project['pictures'][::-1]]
    return [path for path in paths if os.path.exists(path)]


# ---------- pages ----------

def web_path(path: str) -> str:
    return 'file=' + urllib.parse.quote(os.path.abspath(path).replace(os.sep, '/'))


def _picture_tag(path: str | None) -> str:
    try:
        return f'<img src="{html.escape(web_path(thumbnail(path)))}" alt="" loading="lazy">' if path else '<b class="none"></b>'
    except OSError:
        return '<b class="none"></b>'


def cards_html(root: str, chosen: str | None) -> str:
    """All projects as cards. Clicking one opens it."""
    cards = []
    for project in all_projects(root):
        path = next(iter(pictures(root, project)), None) or next(filter(None, (file_of(root, project, x) for x in project['cast'])), None)
        count = len(project['pictures'])
        cards.append(f'<button type="button" class="project{" selected" if project["id"] == chosen else ""}" '
                     f'onclick="studio_send(\'project_open\', \'{project["id"]}\')">{_picture_tag(path)}'
                     f'<span>{html.escape(project["name"])}</span><i>{count} {"picture" if count == 1 else "pictures"}</i></button>')
    return f'<div class="projects">{"".join(cards)}</div>' if cards else '<p class="quiet_text">Your projects will be listed here</p>'


def cast_html(root: str, project: dict | None, chosen: str | None = None) -> str:
    if project is None:
        return ''
    cards = ''.join(
        f'<button type="button" class="member{" selected" if entry["id"] == chosen else ""}" onclick="studio_send(\'member_open\', \'{entry["id"]}\')">'
        f'{_picture_tag(file_of(root, project, entry))}<span>{html.escape(entry["name"])}</span>'
        f'<i>{entry["kind"]}{" · always" if entry["always"] else ""}</i></button>' for entry in project['cast'])
    add = '<button type="button" class="member add" onclick="studio_send(\'member_open\', \'new\')"><b class="none"></b><span>Add new</span><i>Character, place, thing</i></button>'
    return f'<div class="cast">{cards}{add}</div>'


def mention_html(root: str, project: dict | None) -> str:
    """Small buttons above the prompt that write @Name."""
    if project is None:
        return ''
    if not project['cast']:
        return '<p class="quiet_text">Add characters and places under Projects, then use them here</p>'
    chips = ''.join(f'<button type="button" class="mention" data-name="{html.escape(x["name"])}" onclick="studio_mention(this.dataset.name)">'
                    f'{_picture_tag(file_of(root, project, x))}<span>{html.escape(x["name"])}</span></button>' for x in project['cast'])
    return f'<div class="mentions">{chips}</div>'


def follow_html(root: str, project: dict | None) -> str:
    path = project and last_picture(root, project)
    return f'<div class="follow">{_picture_tag(path)}<span>{"From the picture you chose" if project["follow"] else "From the newest picture"}</span></div>' if path else ''


# ---------- stories ----------

LAYOUTS = {'Comic page': 'Square 1:1', 'Picture book': 'Square 1:1', 'Storyboard': 'Wide 16:9', 'Long strip': 'Square 1:1'}  # and the shape of the pictures


def parse_story(text: str | None) -> list[tuple[str, str]]:
    """One scene per line, with an optional caption after a |."""
    scenes = []
    for line in (text or '').splitlines():
        scene, _, caption = line.partition('|')
        if scene.strip():
            scenes.append((scene.strip(), caption.strip()))
    return scenes


def _caption(sheet: Image.Image, box, text: str, unit: int):
    """A caption box at the bottom of a panel, or a speech bubble at the top when the text is in quotes."""
    from modules.layers import clean_layer, sprite
    left, top, right, bottom = box
    speech = len(text) > 1 and text[0] in '"“„«' and text[-1] in '"”“»'
    part = sprite(clean_layer(dict(text=text.strip('"“”„«» ') if speech else text, font='Comic', color='#111111', back='#ffffff',
                                   corner=40 if speech else 0, size=100 * unit / sheet.height, width=100 * (right - left) * 0.8 / sheet.width)), *sheet.size)
    if part is None:
        return
    x = left + (right - left - part.width) // 2 if speech else left + unit // 2
    y = top + unit // 2 if speech else bottom - part.height - unit // 2
    sheet.paste(part, (round(x), round(max(top, y))), part)


def story_pages(images: list[Image.Image], captions: list[str], layout: str, title: str = '') -> list[Image.Image]:
    """Places the pictures of a story on pages of 1654 × 2339 (A4). A long strip is one tall picture for every ten scenes."""
    from modules import layers
    width, height, gap = 1654, 2339, 28
    title, pages = title.strip(), []
    head = 190 if title else 0

    def heading(sheet, color):
        part = layers.sprite(layers.clean_layer(dict(text=title, font='Comic' if layout == 'Comic page' else 'Abril', color=color,
                                                     size=100 * 96 / sheet.height, width=90)), *sheet.size)
        part.thumbnail((width - 80, head - 40))
        sheet.paste(part, ((width - part.width) // 2, (head - part.height) // 2 + 14), part)

    if layout == 'Long strip':
        for start in range(0, len(images), 10):  # phones cannot show one endless picture
            panel = [ImageOps.contain(image.convert('RGB'), (1080, 4000)) for image in images[start:start + 10]]
            sheet = Image.new('RGB', (1080, sum(x.height for x in panel) + gap * (len(panel) - 1)), '#ffffff')
            y = 0
            for image, caption in zip(panel, captions[start:start + 10]):
                sheet.paste(image, ((1080 - image.width) // 2, y))
                if caption:
                    _caption(sheet, (0, y, 1080, y + image.height), caption, 40)
                y += image.height + gap
            pages.append(sheet)
        return pages

    if layout == 'Picture book':
        for number, (image, caption) in enumerate(zip(images, captions)):
            sheet, top = Image.new('RGB', (width, height), '#fbf8f1'), head if number == 0 else 0
            if top:
                heading(sheet, '#1c1a17')
            picture = ImageOps.contain(image.convert('RGB'), (width - 200, height - top - 620))
            sheet.paste(picture, ((width - picture.width) // 2, top + 110))
            if caption:
                part = layers.sprite(layers.clean_layer(dict(text=caption, font='Serif', color='#1c1a17', size=2.6, width=80)), width, height)
                part.thumbnail((width - 200, 400))
                space = top + 110 + picture.height
                sheet.paste(part, ((width - part.width) // 2, space + max(20, (height - space - part.height) // 2 - 20)), part)
            pages.append(sheet)
        return pages

    per_page = 6
    for start in range(0, len(images), per_page):
        part, words = images[start:start + per_page], captions[start:start + per_page]
        top = head if start == 0 else 0
        if layout == 'Storyboard':
            sheet = Image.new('RGB', (width, height), '#ffffff')
            wide, tall = (width - 3 * 60) // 2, (height - top - 4 * 60) // 3
            for i, (image, caption) in enumerate(zip(part, words)):
                x, y = 60 + i % 2 * (wide + 60), top + 60 + i // 2 * (tall + 60)
                picture = ImageOps.contain(image.convert('RGB'), (wide, tall - 130))
                sheet.paste(picture, (x, y))
                note = layers.sprite(layers.clean_layer(dict(text=f'{start + i + 1}  {caption}', font='Poppins light', color='#111111', align='left',
                                                             size=1.25, width=100 * wide / width)), width, height)
                note.thumbnail((wide, 110))
                sheet.paste(note, (x, y + picture.height + 14), note)
        else:
            rows = layers.rows_of(len(part), 2)
            cells = [(a, (top + b * (height - top)) / height, c, (top + d * (height - top)) / height) for a, b, c, d in layers.row_cells(rows)]
            sheet = layers.fill_cells((width, height), part, cells, gap, outline=6)
            for (a, b, c, d), caption in zip(cells, words):
                if caption:
                    _caption(sheet, (a * (width - gap) + gap, b * (height - gap) + gap, c * (width - gap), d * (height - gap)), caption, 40)
        if top:
            heading(sheet, '#111111')
        pages.append(sheet)
    return pages
