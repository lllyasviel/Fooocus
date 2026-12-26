"""Turns a click into tasks for the worker, and puts their pictures together afterwards."""
import functools
import os

from PIL import Image

from modules import layers, makers, photo_editor, projects, studio

# what the reference pictures of a project can be combined with
REFERENCE_ACTIONS = (None, studio.VARIATIONS, studio.REFERENCE, studio.BLEND, studio.EDIT, studio.BACKGROUND)


def make_tasks(new_task, index: dict[str, int], jobs: list[list], labels: list, root: str, project: dict | None = None,
               action: str | None = None, follow: bool = False, follow_project: bool = True, seamless: bool = False, before: list | None = None) -> list:
    """In a project, every @Name is written out and the reference pictures join in right before the task runs.

    `follow` lets each picture carry on from the one before, `follow_project` lets the first one carry on from the project.
    `before` names, for every job, a picture that already exists and comes right before it.
    """
    tasks = []
    for job, label, earlier in zip(jobs, labels, before or [None] * len(jobs)):
        used = []
        if project is not None:
            raw = job[index['prompt']]
            text, used = projects.expand(project, raw)
            fields = ['prompt', 'inpaint_additional_prompt'] + [f'enhance_{tab}_prompt' for tab in range(3)]
            for field in (index[x] for x in fields if x in index):  # these can start with the prompt
                if isinstance(job[field], str) and (job[field] == raw or raw and job[field].startswith(raw + ', ')):
                    job[field] = text + job[field][len(raw):]
        task = new_task(args=job)
        task.label, task.seamless = label, seamless
        if action in REFERENCE_ACTIONS and (used or follow):
            task.prepare = functools.partial(_prepare, root, project and project['id'], [x['id'] for x in used], follow, follow_project, earlier)
        tasks.append(task)
    return tasks


def _prepare(root: str, project_id: str | None, used: list[str], follow: bool, follow_project: bool, earlier: str | None, task, done: list[str]):
    project = projects.load(root, project_id) if project_id else None  # newest version, it may have changed while waiting
    if project is not None:
        projects.add_references(task, projects.references(root, project, [x for x in project['cast'] if x['id'] in used]))
    if follow:
        path = earlier or (done[-1] if done else project and follow_project and projects.last_picture(root, project))
        if path:
            projects.add_references(task, projects.follow_reference(path))


def finish_in_project(root: str, project: dict | None, finish=None):
    """Runs the maker's own last step and adds all pictures to the project."""
    def finished(results):
        extra = finish(results) if finish is not None else []
        if project is not None:
            projects.add_pictures(root, project['id'], [path for _, paths in results for path in paths],
                                  composed=[path for path, _ in extra if path.lower().endswith(studio.IMAGE_EXTENSIONS)])
        return extra
    return finished


# ---------- the last step of every maker ----------

def finish_designs(root: str, name: str, design: list[dict], results) -> list[tuple]:
    extra = []
    for background in (path for _, paths in results for path in paths):
        with Image.open(background) as image:
            sheet = layers.draw_layers(makers.fit(image, makers.TEMPLATES[name]['size']), design)
        path = photo_editor.save(sheet)
        makers.save_design(root, path, background, design)
        extra.append((path, name))
    return extra


def _open_or_blank(path: str | None, size=(1024, 1024)) -> Image.Image:
    """A skipped picture leaves a grey place, so the others stay where they belong."""
    if path and os.path.exists(path):
        with Image.open(path) as image:
            return image.convert('RGB')
    return Image.new('RGB', size, '#808080')


def finish_test(columns: list[str], rows: list[str], tasks: list, results) -> list[tuple]:
    made = {id(task): paths for task, paths in results}
    images = [_open_or_blank(next(iter(made.get(id(task), [])), None)) for task in tasks]
    return [(photo_editor.save(layers.labelled_grid(images, columns, rows)), 'All together')]


def story_plan(root: str, project: dict | None, text: str | None, look: str, again: bool) -> tuple[list[tuple[str, str]], dict[str, str], list[str]]:
    """Returns the scenes, the pictures that can stay (scene -> path) and the scenes that must be drawn."""
    scenes = projects.parse_story(text)
    if not scenes:
        raise studio.StudioError('Write at least one scene. Every line becomes a picture.')
    if len(scenes) > studio.MAX_JOBS:
        raise studio.StudioError(f'That is {len(scenes)} scenes. The limit is {studio.MAX_JOBS} at a time.')
    story = project['story'] if project is not None and not again else {}
    kept = {scene: os.path.join(root, path) for scene, path in (story.get('pictures') or {}).items() if story.get('look') == look}
    kept = {scene: path for scene, path in kept.items() if os.path.exists(path)}
    return scenes, kept, [scene for scene in dict.fromkeys(scene for scene, _ in scenes) if scene not in kept]


def scene_before(scenes: list[tuple[str, str]], kept: dict[str, str], drawn: list[str]) -> list[str | None]:
    """For every scene to draw: the picture of the scene right before it, when that one stays as it is."""
    order = [scene for scene, _ in scenes]
    return [kept.get(order[order.index(scene) - 1]) if order.index(scene) else None for scene in drawn]


def finish_story(root: str, project: dict | None, title: str, text: str, look: str, layout: str,
                 scenes: list[tuple[str, str]], kept: dict[str, str], drawn: list[str], tasks: list, results) -> list[tuple]:
    made = {id(task): paths for task, paths in results}
    found = kept | {scene: made[id(task)][0] for scene, task in zip(drawn, tasks) if made.get(id(task))}
    pages = projects.story_pages([_open_or_blank(found.get(scene)) for scene, _ in scenes], [caption for _, caption in scenes], layout, title or '')
    paths = [photo_editor.save(page) for page in pages]
    extra = [(path, f'Page {i}' if len(paths) > 1 else 'Finished page') for i, path in enumerate(paths, start=1)]
    if layout != 'Long strip':
        book = os.path.splitext(paths[0])[0] + '.pdf'
        pages[0].save(book, save_all=True, append_images=pages[1:], resolution=200)
        extra.append((book, None))
    if project is not None:
        root_path = os.path.realpath(root)
        pictures = {scene: os.path.relpath(os.path.realpath(path), root_path).replace(os.sep, '/') for scene, path in found.items()}
        projects.change(root, project['id'], lambda p: p.update(story=dict(title=title, text=text, look=look, layout=layout, pictures=pictures)))
    return extra
