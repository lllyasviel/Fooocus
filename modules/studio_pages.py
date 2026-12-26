"""The pages Projects, Make and Photo editor: what is on them, and the parts of their buttons that need nothing from other pages."""
import base64
import functools
import html
import io
import json
import os
import types

import gradio as gr
import numpy as np
from PIL import Image

import modules.config
import modules.flags as flags
import modules.gradio_hijack as grh
from modules import layers, makers, photo_editor, projects, studio

NO_PROJECT = 'No project'
QUIET = dict(queue=False, show_progress=False)  # answers right away, also while images are being made
PROJECT_EMPTY = ('<div class="empty tall"><h2>Keep the same people and places</h2><p>Save a character, a place or a thing once. Then write '
                 '@Name in any prompt, and it looks the same in every picture. Come back later and carry on where you stopped.</p></div>')


def show_errors(function):
    """Turns a problem the user can solve into a message on the page."""
    @functools.wraps(function)
    def wrapped(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except ValueError as e:
            if isinstance(e, studio.StudioError) or type(e).__module__ == 'modules.model_links':
                raise gr.Error(str(e))
            raise
    return wrapped


def said(command: str | None) -> str:
    """What a button inside an HTML part sent. studio.js adds a number, so the same button works twice."""
    return (command or '').rpartition(':')[0]


def command_box(name: str):
    return gr.Textbox(visible=False, elem_id=name)


# ---------- projects ----------

def projects_page() -> types.SimpleNamespace:
    ui = types.SimpleNamespace()
    with gr.Row(elem_classes='studio_row'):
        with gr.Column(scale=1, elem_id='projects_panel', elem_classes='side_panel'):
            with gr.Column(elem_classes='section'):
                ui.new_name = gr.Textbox(label='Start a new project', placeholder='For example: Maya and the lighthouse', lines=1, max_lines=1, elem_id='project_new')
                with gr.Row(elem_classes='tools'):
                    ui.create = gr.Button(value='Create project', size='sm', elem_id='project_create')
                    ui.undo = gr.Button(value='Undo delete', size='sm', visible=False, elem_id='project_undo')
            with gr.Column(elem_classes='section last'):
                ui.cards = gr.HTML(elem_id='project_cards')
        with gr.Column(scale=2, elem_id='project_canvas', elem_classes='canvas'):
            ui.empty = gr.HTML(PROJECT_EMPTY, elem_id='project_empty')
            with gr.Column(visible=False, elem_id='project_detail') as ui.detail:
                with gr.Row(elem_id='project_head', elem_classes='tools'):
                    ui.name = gr.Textbox(label='Project name', show_label=False, container=False, lines=1, max_lines=1, elem_id='project_name')
                    ui.resume = gr.Button(value='Continue working', size='sm', elem_id='project_resume')
                    ui.zip = gr.Button(value='Download pictures', size='sm', elem_id='project_zip')
                    ui.delete = gr.Button(value='Delete project', size='sm', elem_id='project_delete')
                ui.file = gr.File(label='Ready to download', visible=False, elem_id='project_file')
                gr.HTML('<h3>Characters, places and things</h3>')
                ui.cast = gr.HTML(elem_id='project_cast')
                with gr.Column(visible=False, elem_id='member_form') as ui.form:
                    with gr.Row():
                        ui.member_image = grh.Image(label='Picture', source='upload', type='numpy', height=240, elem_id='member_image')
                        with gr.Column():
                            ui.kind = gr.Radio(label='What is it', choices=projects.KINDS, value=projects.CHARACTER, elem_id='member_kind', elem_classes='segments')
                            ui.member_name = gr.Textbox(label='Name, for @Name in your prompts', lines=1, max_lines=1, elem_id='member_name')
                            ui.about = gr.Textbox(label='How it looks', lines=3, elem_id='member_about',
                                                  placeholder='a young woman with short red hair, freckles, green raincoat')
                            ui.always = gr.Checkbox(label='In every picture, even without @Name', value=False, container=False, elem_id='member_always')
                    with gr.Row(elem_classes='tools'):
                        ui.member_save = gr.Button(value='Save', size='sm', elem_id='member_save')
                        ui.member_describe = gr.Button(value='Describe from the picture', size='sm', elem_id='member_describe')
                        ui.member_draw = gr.Button(value='Draw it', size='sm', elem_id='member_draw')
                        ui.member_remove = gr.Button(value='Remove', size='sm', elem_id='member_remove')
                        ui.member_close = gr.Button(value='Close', size='sm', elem_id='member_close')
                with gr.Row(elem_id='project_settings'):
                    ui.closeness = gr.Slider(label='How closely pictures follow the characters and places', minimum=20, maximum=150, step=5, value=100,
                                             info='Lower gives more freedom, higher copies the pictures more', elem_id='project_closeness')
                    ui.notes = gr.Textbox(label='Notes', lines=2, placeholder='Ideas, what comes next', elem_id='project_notes')
                gr.HTML('<h3>Pictures</h3>')
                ui.gallery = gr.Gallery(label='Pictures of this project', show_label=False, object_fit='cover', columns=6, height='auto',
                                        allow_preview=False, elem_id='project_gallery')
                ui.no_pictures = gr.HTML('<p class="quiet_text">Everything you make while this project is open is collected here. '
                                         'Press Continue working to start.</p>', visible=False, elem_id='project_no_pictures')
                with gr.Row(elem_classes='tools', visible=False, elem_id='project_tools_row') as ui.picture_tools:
                    ui.picked = gr.HTML(elem_id='project_picked')
                    ui.follow = gr.Button(value='Continue from this', size='sm', elem_id='project_follow')
                    ui.input = gr.Button(value='Use as input image', size='sm', elem_id='project_input')
                    ui.cast_from = gr.Button(value='Make a character or place of it', size='sm', elem_id='project_cast_from')
                    ui.editor = gr.Button(value='Photo editor', size='sm', elem_id='project_editor')
                    ui.drop = gr.Button(value='Take out of the project', size='sm', elem_id='project_drop')
    ui.open, ui.member_open = command_box('project_open'), command_box('member_open')
    ui.member_id = command_box('member_id')
    ui.paths, ui.picked_path, ui.trashed = gr.State([]), gr.State(None), gr.State(None)
    return ui


def project_or_none(root: str, project_id: str | None) -> dict | None:
    try:
        return projects.load(root, project_id) if project_id else None
    except studio.StudioError:
        return None


def project_changes(root: str, project_id: str | None) -> list:
    """The parts of a project that change while working: chips at the prompt, last picture, cards, cast, pictures."""
    project = project_or_none(root, project_id)
    paths = projects.pictures(root, project)[:200] if project else []
    return [projects.mention_html(root, project), projects.follow_html(root, project), projects.cards_html(root, project_id),
            projects.cast_html(root, project), gr.update(value=[studio.thumbnail(path) for path in paths], visible=bool(paths)), gr.update(visible=not paths),
            paths, gr.update(visible=False), None]


def project_opened(root: str, project_id: str | None) -> list:
    """Everything that belongs to the open project, for the Create page and the Projects page."""
    project = project_or_none(root, project_id)
    names = [NO_PROJECT] + [x['name'] for x in projects.all_projects(root)]
    shown = project or {'name': '', 'notes': '', 'closeness': 100}
    return [gr.update(choices=names, value=project['name'] if project else NO_PROJECT), gr.update(visible=project is not None),
            gr.update(visible=project is None), gr.update(visible=project is not None), shown['name'], shown['notes'], shown['closeness'],
            gr.update(visible=False), gr.update(visible=False)] + project_changes(root, project_id)


def member_form(root: str, project_id: str | None, member_id: str, image=None) -> list:
    """Opens the form: empty, with a picture that was just made, or with a saved character."""
    project = projects.load(root, project_id)
    entry = projects.member(project, member_id) or {'id': '', 'kind': projects.CHARACTER, 'name': '', 'about': '', 'always': False}
    path = projects.file_of(root, project, entry)
    return [gr.update(visible=True), entry['id'], entry['kind'], entry['name'], entry['about'], entry['always'],
            studio.load_image(path) if path else image, gr.update(visible=bool(entry['id'])), projects.cast_html(root, project, entry['id'])]


def connect_projects(ui, create, note, workspace, studio_image, editor, describe):
    """`create` holds the parts of a project that are visible on the Create page."""
    root, pid, to_create = modules.config.path_outputs, create.project_id, gr.Tabs.update(selected='create')
    changing = [create.mentions, create.follow_card, ui.cards, ui.cast, ui.gallery, ui.no_pictures, ui.paths, ui.picture_tools, ui.picked_path]
    everything = [pid, create.choice, create.tools, ui.empty, ui.detail, ui.name, ui.notes, ui.closeness, ui.file, ui.form] + changing
    ui.refresh = dict(fn=lambda project_id: project_changes(root, project_id), inputs=pid, outputs=changing, **QUIET)

    def show(project_id):
        project_id = project_id if project_or_none(root, project_id) else ''
        if studio.read_library(root)['project'] != project_id:
            studio.change_library(root, lambda library: library.update(project=project_id))  # opened again next time
        return [project_id] + project_opened(root, project_id)

    def create_project(name):
        return show(projects.create(root, name)['id']) + ['', studio.note_html('Project created')]

    def rename(project_id, name):
        project = project_or_none(root, project_id)
        if project is None or (name or '').strip() == project['name']:
            return [gr.update()] * 2
        projects.rename(root, project_id, name)
        return project_opened(root, project_id)[0], projects.cards_html(root, project_id)

    def keep(project_id, key, value):
        project = project_or_none(root, project_id)
        if project is not None and project[key] != value:
            projects.change(root, project_id, lambda p: p.update({key: value}))

    def delete(project_id):
        trashed = projects.delete(root, project_id)  # before the list is drawn
        return show('') + [trashed, gr.update(visible=True), studio.note_html('Project deleted, its pictures are still in the history')]

    def undo(trashed):
        return show(projects.restore(root, trashed)) + [None, gr.update(visible=False)]

    def save_member(project_id, member_id, kind, name, about, image, always):
        projects.save_member(root, project_id, member_id or None, kind, name, about, image, always, studio.cut_out)
        return project_changes(root, project_id) + [gr.update(visible=False), studio.note_html(f'Saved. Write @{" ".join(name.split())} in a prompt')]

    def remove_member(project_id, member_id):
        projects.remove_member(root, project_id, member_id)
        return project_changes(root, project_id) + [gr.update(visible=False)]

    def picked(paths, evt: gr.SelectData):
        path = paths[evt.index]
        return path, studio.picture_html(path, 'Chosen picture'), gr.update(visible=True)

    def existing(path):
        if not path or not os.path.exists(path):
            raise studio.StudioError('Choose a picture first.')
        return path

    def continue_from(project_id, path):
        relative = studio._relative(root, existing(path))
        projects.change(root, project_id, lambda p: p.update(follow=relative))
        return project_changes(root, project_id) + [True, to_create, studio.note_html('The next picture carries on from this one')]

    def drop(project_id, path):
        relative = studio._relative(root, existing(path))
        projects.change(root, project_id, lambda p: p.update(pictures=[x for x in p['pictures'] if x != relative], follow=None if p['follow'] == relative else p['follow']))
        return project_changes(root, project_id)

    ui.show, ui.everything, ui.continue_from = show, everything, show_errors(continue_from)
    on = lambda event, function, inputs, outputs, **more: event(show_errors(function), inputs=inputs, outputs=outputs, **(QUIET | more))
    form = [ui.form, ui.member_id, ui.kind, ui.member_name, ui.about, ui.always, ui.member_image, ui.member_remove, ui.cast]
    member = [ui.kind, ui.member_name, ui.about, ui.member_image, ui.always]
    to_form = "() => { setTimeout(() => document.getElementById('member_form').scrollIntoView({block: 'nearest'}), 150); }"

    ui.open.change(lambda command: show(said(command)), inputs=ui.open, outputs=everything, **QUIET)
    create.choice.input(lambda name: show((projects.by_name(root, name) or {}).get('id', '')), inputs=create.choice, outputs=everything, **QUIET)
    for event in (ui.create.click, ui.new_name.submit):
        on(event, create_project, ui.new_name, everything + [ui.new_name, note])
    for event in (ui.name.submit, ui.name.blur):
        on(event, rename, [pid, ui.name], [create.choice, ui.cards])
    ui.notes.blur(lambda project_id, text: keep(project_id, 'notes', (text or '')[:4000]), inputs=[pid, ui.notes], **QUIET)
    ui.closeness.change(lambda project_id, value: keep(project_id, 'closeness', value), inputs=[pid, ui.closeness], **QUIET)
    on(ui.delete.click, delete, pid, everything + [ui.trashed, ui.undo, note])
    on(ui.undo.click, undo, ui.trashed, everything + [ui.trashed, ui.undo])
    on(ui.zip.click, lambda project_id: gr.update(visible=True, value=studio.zip_images(projects.pictures(root, projects.load(root, project_id)))), pid, ui.file, queue=True, show_progress=True)

    on(ui.member_open.change, lambda project_id, command: member_form(root, project_id, said(command)), [pid, ui.member_open], form) \
        .success(None, _js=to_form)
    on(ui.member_save.click, save_member, [pid, ui.member_id] + member, changing + [ui.form, note], queue=True, show_progress=True)
    on(ui.member_describe.click, describe, ui.member_image, ui.about, queue=True, show_progress=True)
    on(ui.member_remove.click, remove_member, [pid, ui.member_id], changing + [ui.form])
    on(ui.member_close.click, lambda project_id: (gr.update(visible=False), projects.cast_html(root, project_or_none(root, project_id))), pid, [ui.form, ui.cast])

    ui.gallery.select(picked, inputs=ui.paths, outputs=[ui.picked_path, ui.picked, ui.picture_tools], **QUIET)
    on(ui.follow.click, continue_from, [pid, ui.picked_path], changing + [create.follow, workspace, note])
    on(ui.input.click, lambda path: (studio.load_image(existing(path)), to_create), ui.picked_path, [studio_image, workspace])
    on(ui.cast_from.click, lambda project_id, path: member_form(root, project_id, 'new', studio.load_image(existing(path))), [pid, ui.picked_path], form) \
        .success(None, _js=to_form)
    on(ui.editor.click, lambda path, was_design: open_in_editor(editor, existing(path), was_design) + [gr.Tabs.update(selected='editor')],
       [ui.picked_path, editor.is_design], [editor.image, editor.is_design] + editor.inputs + [workspace])
    on(ui.drop.click, drop, [pid, ui.picked_path], changing)


# ---------- make ----------

def make_page() -> types.SimpleNamespace:
    ui = types.SimpleNamespace()
    first = next(iter(makers.TEMPLATES))
    with gr.Row(elem_classes='studio_row'):
        with gr.Column(scale=1, elem_id='make_panel', elem_classes='side_panel'):
            with gr.Tabs(elem_id='make_tabs'):
                with gr.Tab(label='Designs', id='designs') as ui.design_tab:
                    ui.template = gr.Textbox(value=first, visible=False)
                    ui.template_pick = command_box('template_pick')
                    ui.cards = gr.HTML('<p class="quiet_text">Drawing the designs, the first time takes a few seconds</p>', elem_id='template_cards')
                    ui.subject = gr.Textbox(label='What should be in the picture', lines=2, placeholder='a red fox in the snow', elem_id='design_subject')
                    ui.title = gr.Textbox(label='Title', lines=1, max_lines=2, elem_id='design_title')
                    ui.line = gr.Textbox(label='Second line (optional)', lines=1, max_lines=2, elem_id='design_line')
                    ui.extra = gr.Textbox(label='Badge', lines=1, max_lines=1, visible=False, elem_id='design_extra')
                    ui.design_count = gr.Slider(label='Number of versions', minimum=1, maximum=8, step=1, value=2)
                    gr.HTML('<p class="quiet_text">Afterwards you can still change and move every word in the photo editor</p>')
                    with gr.Row(elem_classes='bar'):
                        ui.design_go = gr.Button(value='Make design', elem_classes='go', elem_id='design_go')
                with gr.Tab(label='Product photos', id='products') as ui.product_tab:
                    ui.product_image = grh.Image(label='Photo of your product', source='upload', type='numpy', height=200, elem_id='product_image')
                    ui.product_about = gr.Textbox(label='What is it', lines=1, max_lines=2, placeholder='a green glass bottle of olive oil', elem_id='product_about')
                    ui.scenes = gr.CheckboxGroup(label='Backgrounds, one photo for each', choices=list(makers.SCENES), value=list(makers.SCENES)[:4],
                                                 elem_id='product_scenes', elem_classes='chips')
                    ui.own_scenes = gr.Textbox(label='Own backgrounds, one per line (optional)', lines=2, elem_id='product_own')
                    ui.product_shape = gr.Radio(label='Shape', choices=studio.size_choices(), value='Square 1:1', elem_id='product_shape', elem_classes='segments')
                    ui.product_size = gr.Slider(label='Size of the product', minimum=20, maximum=95, step=1, value=55)
                    ui.product_lower = gr.Slider(label='Height in the picture', minimum=20, maximum=90, step=1, value=58)
                    ui.product_count = gr.Slider(label='Photos for each background', minimum=1, maximum=4, step=1, value=1)
                    ui.product_cut = gr.State(None)
                    with gr.Row(elem_classes='bar'):
                        ui.product_go = gr.Button(value='Make product photos', elem_classes='go', elem_id='product_go')
                with gr.Tab(label='Story and comic', id='story') as ui.story_tab:
                    ui.story_title = gr.Textbox(label='Title (optional)', lines=1, max_lines=1, elem_id='story_title')
                    ui.story_text = gr.Textbox(label='Scenes, one per line', lines=8, elem_id='story_text',
                                               placeholder='@Maya opens the door of an old lighthouse | It had been empty for years\n@Maya climbs the stairs | "Hello? Is anybody here?"',
                                               info='Text after | goes under the picture, in "quotes" it becomes a speech bubble')
                    ui.story_layout = gr.Radio(label='Layout', choices=list(projects.LAYOUTS), value='Comic page', elem_id='story_layout', elem_classes='segments')
                    ui.story_look = gr.Dropdown(label='Look', choices=list(studio.LOOKS), value='Comic' if 'Comic' in studio.LOOKS else next(iter(studio.LOOKS)), elem_id='story_look')
                    ui.story_follow = gr.Checkbox(label='Carry the surroundings on from scene to scene', value=True, container=False, elem_id='story_follow')
                    ui.story_again = gr.Checkbox(label='Draw every scene again', value=False, container=False, elem_id='story_again')
                    gr.HTML('<p class="quiet_text">Inside a project, characters stay the same, and only new or changed scenes are drawn</p>')
                    with gr.Row(elem_classes='bar'):
                        ui.story_go = gr.Button(value='Make story', elem_classes='go', elem_id='story_go')
                with gr.Tab(label='Settings test', id='test') as ui.test_tab:
                    axes = makers.test_axes()
                    ui.test_prompt = gr.Textbox(label='Prompt', lines=2, placeholder='The same prompt and seed for every picture', elem_id='test_prompt')
                    ui.across = gr.Dropdown(label='Compare', choices=list(axes), value='Speed or quality', elem_id='test_across')
                    ui.across_values = gr.CheckboxGroup(label='Values', show_label=False, choices=list(axes['Speed or quality'][1]),
                                                        value=list(axes['Speed or quality'][1])[:3], elem_id='test_across_values', elem_classes='chips')
                    ui.down = gr.Dropdown(label='And also compare', choices=[makers.NOTHING] + list(axes), value=makers.NOTHING, elem_id='test_down')
                    ui.down_values = gr.CheckboxGroup(label='Values', show_label=False, choices=[], value=[], visible=False, elem_id='test_down_values', elem_classes='chips')
                    with gr.Row(elem_classes='bar'):
                        ui.test_go = gr.Button(value='Make test', elem_classes='go', elem_id='test_go')
        with gr.Column(scale=2, elem_id='make_canvas', elem_classes='canvas'):
            ui.preview = gr.HTML(elem_id='make_preview')
    connect_make_previews(ui)
    return ui


def _note(text: str) -> str:
    return f'<div class="preview"><div class="empty"><p>{html.escape(text)}</p></div></div>'


def design_view(name, title, line, extra) -> str:
    return studio.image_html(makers.design_preview(name, (title or '').strip(), (line or '').strip(), (extra or '').strip()))


def first_view(cards, *form):
    """Drawing the cards takes a moment, so it waits until the page is opened for the first time."""
    return (gr.update(), gr.update()) if '<button' in cards else (makers.template_cards(form[0]), design_view(*form))


def pick_template(command, title, line, extra) -> list:
    name = said(command)
    if name not in makers.TEMPLATES:
        return [gr.update()] * 4
    badge = makers.TEMPLATES[name].get('extra')
    return [name, makers.template_cards(name), gr.update(visible=badge is not None, value=extra or badge or ''), design_view(name, title, line, extra)]


@show_errors
def cut_product(image):
    return None if image is None else studio.cut_out(image)


@show_errors
def product_view(cut, shape, size, lower) -> str:
    if cut is None:
        return _note('Add a photo of your product. Its background is removed automatically')
    return studio.image_html(Image.fromarray(makers.place_product(cut, shape, size, lower)[0]))


def story_view(title, text, layout) -> str:
    scenes = projects.parse_story(text)[:12]
    if not scenes:
        return _note('Write one scene per line to see how the pages will look')
    blank = [Image.new('RGB', (480, 480), '#%02x%02x%02x' % ((178 + 11 * (i % 4),) * 3)) for i in range(len(scenes))]
    pages = projects.story_pages(blank, [caption for _, caption in scenes], layout, title or '')[:4]
    images = ''.join(f'<img src="{html.escape(studio._data_uri(page, 900))}" alt="Page {i}">' for i, page in enumerate(pages, start=1))
    return f'<div class="preview pages">{images}</div>'


def axis_values(name, preselect=3):
    values = list(makers.test_axes().get(name, ('', {}))[1])
    return gr.update(choices=values, value=values[:preselect], visible=bool(values))


def test_view(across_values, down, down_values) -> str:
    if not across_values:
        return _note('Choose what you want to compare')
    rows = down_values if down != makers.NOTHING and down_values else ['']
    return studio.image_html(makers.grid_preview(list(across_values)[:12], list(rows)[:12]))


def connect_make_previews(ui):
    """The preview on the right follows the form on the left. Nothing here needs the image model."""
    words = [ui.title, ui.line, ui.extra]
    design = dict(fn=design_view, inputs=[ui.template] + words, outputs=ui.preview, **QUIET)
    ui.design_tab.select(**design)
    for box in words:
        box.change(**design)
    ui.template_pick.change(pick_template, inputs=[ui.template_pick] + words, outputs=[ui.template, ui.cards, ui.extra, ui.preview], **QUIET)

    place = [ui.product_cut, ui.product_shape, ui.product_size, ui.product_lower]
    product = dict(fn=product_view, inputs=place, outputs=ui.preview, **QUIET)
    ui.product_tab.select(**product)
    ui.product_image.change(cut_product, inputs=ui.product_image, outputs=ui.product_cut, queue=False).then(**product)
    for control in place[1:]:
        control.change(**product)

    story = dict(fn=story_view, inputs=[ui.story_title, ui.story_text, ui.story_layout], outputs=ui.preview, **QUIET)
    ui.story_tab.select(**story)
    ui.story_layout.change(**story)
    ui.story_title.blur(**story)
    ui.story_text.blur(**story)

    test = dict(fn=test_view, inputs=[ui.across_values, ui.down, ui.down_values], outputs=ui.preview, **QUIET)
    ui.test_tab.select(**test)
    for axis, values in ((ui.across, ui.across_values), (ui.down, ui.down_values)):
        axis.input(axis_values, inputs=axis, outputs=values, **QUIET).then(**test)
        values.input(**test)


# ---------- photo editor ----------

def _layer_form() -> str:
    """Settings of the chosen layer. Plain HTML, because studio.js applies them without waiting for the server."""
    options = lambda values: ''.join(f'<option>{html.escape(x)}</option>' for x in values)
    slider = lambda key, text, kinds, low, high, step=1: (
        f'<label data-for="{kinds}"><span>{text}</span><input type="range" data-key="{key}" min="{low}" max="{high}" step="{step}"></label>')
    check = lambda key, text, kinds: f'<label class="check" data-for="{kinds}"><input type="checkbox" data-key="{key}"><span>{text}</span></label>'
    places = ''.join(f'<button type="button" data-place="{column},{row}" aria-label="{name}" title="{name}"></button>' for name, (column, row) in layers.POSITIONS.items())
    return (
        '<div id="layer_tools"><div class="row"><button type="button" class="add_text" onclick="layer_add({kind: \'text\', text: \'Your text\', size: 9, y: 80, shadow: true})">Add text</button>'
        f'<select id="layer_shape" aria-label="Add a shape" onchange="if (this.value) {{ layer_add({{kind: \'shape\', shape: this.value, size: 24, color: \'#ff7a45\'}}); this.value = \'\'; }}">'
        f'<option value="">Add a shape</option>{options(layers.SHAPES)}</select></div><ul id="layer_list" aria-label="Layers, the first one is on top"></ul>'
        '<p id="layer_hint" class="quiet_text">Drag things on the picture to move them. Pull a corner to change the size, the round handle turns.</p>'
        '<div id="layer_form" hidden>'
        '<label data-for="text"><span>Text</span><textarea data-key="text" rows="2" maxlength="600"></textarea></label>'
        f'<label data-for="text"><span>Font</span><select data-key="font">{options(layers.FONTS)}</select></label>'
        f'<label data-for="shape"><span>Shape</span><select data-key="shape">{options(layers.SHAPES)}</select></label>'
        '<div class="row"><label data-for="text shape"><span>Colour</span><input type="color" data-key="color"></label>'
        '<label data-for="text"><span>Behind the text</span><i class="row"><input type="checkbox" data-key="back_on" aria-label="Colour behind the text">'
        '<input type="color" data-key="back" aria-label="Colour behind the text"></i></label></div>'
        f'<div class="row">{check("outline", "Outline", "text")}{check("shadow", "Shadow", "text")}</div>'
        f'<label data-for="text"><span>Lines</span><select data-key="align"><option value="left">Left</option><option value="center">Centre</option><option value="right">Right</option></select></label>'
        + slider('size', 'Size', 'text image shape', 1, 120, 0.5) + slider('width', 'Line width', 'text', 10, 100) + slider('stretch', 'Height', 'shape', 5, 400)
        + slider('corner', 'Round corners', 'text shape', 0, 50) + slider('angle', 'Turn', 'text image shape', -180, 180) + slider('opacity', 'Strength', 'text image shape', 5, 100)
        + f'<p class="label">Position</p><div class="places" role="group" aria-label="Position">{places}</div></div></div>')


def editor_page() -> types.SimpleNamespace:
    ui = types.SimpleNamespace(settings={})
    s = ui.settings  # the names are the keys of photo_editor.DEFAULTS
    with gr.Row(elem_classes='studio_row'):
        with gr.Column(scale=1, elem_id='editor_panel', elem_classes='side_panel'):
            ui.image = grh.Image(label='Image to edit', source='upload', type='numpy', height=180, elem_id='editor_image')
            with gr.Tabs(elem_id='editor_tabs'):
                with gr.Tab(label='Crop') as ui.crop_tab:
                    with gr.Column(elem_id='editor_shape'):
                        gr.HTML('<p class="quiet_text">Drag the box on the picture. A shape keeps its proportions.</p>')
                        s['ratio'] = gr.Radio(label='Shape', choices=list(photo_editor.RATIOS), value='Original', elem_id='editor_ratio', elem_classes='segments')
                        s['turn'] = gr.Radio(label='Turn', choices=list(photo_editor.TURNS), value='0°', elem_classes='segments')
                        s['straighten'] = gr.Slider(label='Straighten', minimum=-45, maximum=45, step=0.5, value=0)
                        with gr.Row():
                            s['mirror'] = gr.Checkbox(label='Mirror', value=False, container=False)
                            s['upside_down'] = gr.Checkbox(label='Upside down', value=False, container=False)
                    s['crop'] = gr.Textbox(value='', visible=False, elem_id='editor_crop')
                others = []
                with gr.Tab(label='Light') as tab:
                    others.append(tab)
                    s['auto'] = gr.Checkbox(label='Auto contrast', value=False, container=False)
                    for name, text in [('brightness', 'Brightness'), ('contrast', 'Contrast'), ('saturation', 'Colour strength'), ('warmth', 'Warmth')]:
                        s[name] = gr.Slider(label=text, minimum=-100, maximum=100, step=1, value=0)
                    for name, text in [('sharpness', 'Sharpness'), ('blur', 'Blur'), ('vignette', 'Dark corners'), ('grain', 'Film grain')]:
                        s[name] = gr.Slider(label=text, minimum=0, maximum=100, step=1, value=0)
                with gr.Tab(label='Filter') as tab:
                    others.append(tab)
                    s['filter'] = gr.Radio(label='Filter', choices=photo_editor.FILTERS, value='None', elem_id='editor_filter')
                with gr.Tab(label='Layers') as tab:
                    others.append(tab)
                    gr.HTML(_layer_form(), elem_id='layer_panel')
                    with gr.Column(elem_classes='no_refresh'):
                        ui.layer_image = grh.Image(label='Add a picture or logo', source='upload', type='pil', image_mode='RGBA', height=110, elem_id='layer_image')
                        ui.layer_cut = gr.Checkbox(label='Remove its background first', value=False, container=False, elem_id='layer_cut')
                    s['layers'] = gr.Textbox(value='', visible=False, elem_id='editor_layers')
                with gr.Tab(label='Frame') as tab:
                    others.append(tab)
                    s['frame'] = gr.Radio(label='Frame', choices=layers.FRAMES, value='None', elem_id='editor_frame', elem_classes='segments')
                    s['frame_size'] = gr.Slider(label='Size', minimum=0, maximum=30, step=1, value=5)
                    s['frame_color'] = gr.ColorPicker(label='Colour', value='#ffffff')
                with gr.Tab(label='Collage') as tab, gr.Column(elem_classes='no_refresh'):
                    others.append(tab)
                    ui.collage_files = gr.File(label='Pictures for the collage', file_count='multiple', file_types=['image'], elem_id='collage_files')
                    ui.collage_layout = gr.Radio(label='Layout', choices=layers.COLLAGES, value='Grid', elem_id='collage_layout', elem_classes='segments')
                    ui.collage_ratio = gr.Radio(label='Shape', choices=[x for x in photo_editor.RATIOS if x != 'Original'], value='1:1', elem_classes='segments')
                    ui.collage_gap = gr.Slider(label='Space between', minimum=0, maximum=10, step=0.5, value=1.5)
                    ui.collage_corner = gr.Slider(label='Round corners', minimum=0, maximum=50, step=1, value=0)
                    ui.collage_color = gr.ColorPicker(label='Background colour', value='#ffffff')
                    ui.collage_go = gr.Button(value='Make collage', size='sm', elem_id='collage_go')
                with gr.Tab(label='Save as') as tab, gr.Column(elem_classes='no_refresh'):
                    others.append(tab)
                    ui.format = gr.Radio(label='File type', choices=flags.OutputFormat.list(), value='png', elem_classes='segments')
                    ui.size = gr.Radio(label='Longest side', choices=list(photo_editor.SIZES), value='Original size', elem_classes='segments',
                                       info='Never makes the image larger')
                    ui.quality = gr.Slider(label='Quality (jpeg and webp)', minimum=30, maximum=100, step=1, value=92)
            with gr.Row(elem_id='editor_bar', elem_classes='bar'):
                ui.save = gr.Button(value='Save image', elem_id='editor_save', elem_classes='go')
        with gr.Column(scale=2, elem_id='editor_canvas', elem_classes='canvas'):
            ui.preview = gr.HTML(studio.EDITOR_EMPTY, elem_id='editor_preview')
            with gr.Row(elem_classes='tools', elem_id='editor_tools'):
                ui.original = gr.Checkbox(label='Show original', value=False, container=False, elem_id='editor_original')
                ui.reset = gr.Button(value='Reset everything', size='sm', elem_id='editor_reset')
                ui.input = gr.Button(value='Use as input image', size='sm', elem_id='editor_input')
                ui.refresh = gr.Button(value='Refresh', visible=False, elem_id='editor_refresh')
            ui.file = gr.File(label='Saved image', visible=False, elem_id='editor_file')
    ui.tabs = [ui.crop_tab] + others
    ui.names = [name for name in photo_editor.DEFAULTS if name in s]
    ui.inputs = [s[name] for name in ui.names]
    ui.mode = gr.Textbox(value='crop', visible=False)
    ui.source = gr.State(None)  # kept on the server, so a slider does not upload the image again
    ui.is_design = gr.State(False)
    # what the visible preview was made from; in the page, because gr.State only knows the last answer that was sent
    ui.shown = gr.Textbox(visible=False)
    return ui


def _png_uri(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode()


def stage_html(image: Image.Image, settings: dict, mode: str) -> str:
    """The preview with things to drag on it: the crop box, or every layer as its own picture."""
    s, on_top = photo_editor.DEFAULTS | settings, ''
    base = photo_editor.edit(image, s, 1280, cropping=mode == 'crop')
    if mode == 'crop':
        left, top, right, bottom = photo_editor.crop_box(s['crop'], s['ratio'], *base.size)
        ratio = photo_editor.RATIOS.get(s['ratio'])
        handles = ''.join(f'<i data-side="{side}"></i>' for side in ('n', 'e', 's', 'w', 'nw', 'ne', 'se', 'sw'))
        on_top = (f'<div class="crop_box" tabindex="0" role="group" aria-label="Part that is kept. Arrow keys move it, Shift and arrow keys change its size" '
                  f'data-ratio="{ratio * base.height / base.width if ratio else ""}" '
                  f'style="left:{left:.3f}%;top:{top:.3f}%;width:{right - left:.3f}%;height:{bottom - top:.3f}%">{handles}</div>')
    else:
        parts = []
        for layer in layers.parse_layers(s['layers']):
            part = layers.sprite(layer, *base.size)
            if part is not None:
                name = layer['text'] if layer['kind'] == 'text' else layer['shape'] if layer['kind'] == 'shape' else 'Picture'
                parts.append(f'<div class="layer" data-id="{layer["id"]}" tabindex="0" role="button" aria-label="{html.escape(name)}" '
                             f'style="left:{layer["x"]:.3f}%;top:{layer["y"]:.3f}%;width:{100 * part.width / base.width:.3f}%;'
                             f'transform:translate(-50%,-50%) rotate({layer["angle"]:.2f}deg)">'
                             f'<img src="{_png_uri(part)}" alt="" draggable="false" style="opacity:{layer["opacity"] / 100:.2f}"></div>')
        on_top = f'<div class="on_top">{"".join(parts)}</div>'
    return (f'<div class="preview"><div class="stage {"cropping" if mode == "crop" else "looking"}">'
            f'<img src="{studio._data_uri(base)}" alt="Preview of the edited image" draggable="false">{on_top}</div></div>')


def connect_editor(ui, note):
    root = modules.config.path_outputs
    as_settings = lambda values: dict(zip(ui.names, values))

    def refresh(source, show_original, mode, *values):
        shown = repr((id(source), show_original, mode, values))
        if source is None:
            return studio.EDITOR_EMPTY, shown
        return studio.image_html(photo_editor.edit(source, {}, 1280)) if show_original else stage_html(source, as_settings(values), mode), shown

    def outdated(shown, source, show_original, mode, *values):
        # a slow preview can arrive after a newer one and replace it
        if shown == repr((id(source), show_original, mode, values)):
            return gr.update(), gr.update()
        return refresh(source, show_original, mode, *values)

    @show_errors
    def add_picture(image, cut, text, source):
        if image is None:
            return gr.update(), gr.update()
        if cut:
            image = Image.fromarray(studio.cut_out(np.array(image.convert('RGB'))))
        layer = layers.clean_layer({'kind': 'image', 'src': layers.store_image(image), 'size': 25})
        if source is not None:
            layer = layers.place_layer(layer, 'Bottom right', *source.size)
        return json.dumps(layers.parse_layers(text) + [layer]), None

    @show_errors
    def make_collage(files, layout, ratio, gap, corner, color):
        images, failed = studio.load_images([file.name for file in files or []])
        if len(images) < 2:
            raise studio.StudioError('Add at least two pictures.' + (f' Could not read: {", ".join(failed)}' if failed else ''))
        sheet = layers.collage([Image.fromarray(x) for x in images], layout, photo_editor.RATIOS[ratio], gap, corner, color)
        return np.array(sheet), '', gr.update(visible=False)

    @show_errors
    def save(source, file_format, size, quality, *values):
        if source is None:
            raise studio.StudioError('Add an image first.')
        s = as_settings(values)
        path = photo_editor.save(photo_editor.finish(source, s), file_format, size, quality)
        if layers.parse_layers(s['layers']):  # keep what is under the layers, so they can still be moved later
            makers.save_design(root, path, photo_editor.save_background(photo_editor.edit(source, s), path), layers.parse_layers(s['layers']))
        return gr.update(value=path, visible=True), studio.note_html('Saved, you can also find it in the history')

    state = [ui.source, ui.original, ui.mode] + ui.inputs
    shown = dict(outputs=[ui.preview, ui.shown], **QUIET)
    again = dict(fn=refresh, inputs=state, **shown)
    events = [ui.refresh.click(**again)]  # clicked by studio.js when a setting changes
    changes = [ui.image.change(lambda image: (None if image is None else Image.fromarray(image), gr.update(visible=False)), inputs=ui.image,
                               outputs=[ui.source, ui.file], **QUIET),
               ui.layer_image.change(add_picture, inputs=[ui.layer_image, ui.layer_cut, ui.settings['layers'], ui.source],
                                     outputs=[ui.settings['layers'], ui.layer_image], **QUIET),
               ui.reset.click(lambda: [photo_editor.DEFAULTS[name] for name in ui.names] + [False], outputs=ui.inputs + [ui.original], **QUIET)]
    changes += [tab.select(lambda mode='crop' if tab is ui.crop_tab else 'look': mode, outputs=ui.mode, **QUIET) for tab in ui.tabs]
    events += [change.then(**again) for change in changes]
    for event in events:
        event.then(outdated, inputs=[ui.shown] + state, **shown)
    ui.collage_go.click(make_collage, inputs=[ui.collage_files, ui.collage_layout, ui.collage_ratio, ui.collage_gap, ui.collage_corner, ui.collage_color],
                        outputs=[ui.image, ui.settings['crop'], ui.file], queue=False)
    ui.save.click(save, inputs=[ui.source, ui.format, ui.size, ui.quality] + ui.inputs, outputs=[ui.file, note], queue=False)

    def finished_image(source, *values):
        if source is None:
            raise gr.Error('Add an image first.')
        return np.array(photo_editor.finish(source, as_settings(values)))

    ui.finished_image = finished_image


def open_in_editor(ui, path: str, was_design: bool) -> list:
    """For the outputs image, is_design and all settings. A design opens with words and shapes that can still be changed."""
    design = makers.load_design(modules.config.path_outputs, path)
    if design is None:  # an ordinary picture keeps the chosen filter and a watermark, but not the words of an earlier design
        changes = {'crop': ''} | ({'layers': ''} if was_design else {})
        return [studio.load_image(path), False] + [changes.get(name, gr.update()) for name in ui.names]
    background, found = design
    changes = photo_editor.DEFAULTS | {'layers': json.dumps(found)}
    return [np.array(background), True] + [changes[name] for name in ui.names]
