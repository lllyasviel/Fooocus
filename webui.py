import functools
import html
import re
import threading
import types
import gradio as gr
import random
import os
import json
import time
import shared
import modules.config
import fooocus_version
import modules.html
import modules.async_worker as worker
import modules.constants as constants
import modules.flags as flags
import modules.gradio_hijack as grh
import modules.style_sorter as style_sorter
import modules.meta_parser
import modules.studio as studio
import modules.studio_pages as pages
import modules.studio_run as studio_run
import modules.layers as layers
import modules.makers as makers
import modules.model_links as model_links
import modules.projects as projects
import modules.translate as translate
import args_manager
import copy
import launch
from PIL import Image
from extras.inpaint_mask import SAMOptions

from modules.sdxl_styles import legal_style_names
from modules.private_logger import get_current_html_path
from modules.ui_gradio_extensions import reload_javascript
from modules.auth import auth_enabled, check_auth
from modules.util import is_json
from modules.studio_queue import Batch, StudioQueue

OUTPUTS = modules.config.path_outputs
KEEP_RESULTS = 1800  # seconds a finished run is still shown to a page that is opened again
gpu_lock = threading.Lock()


def interrupt():
    import ldm_patched.modules.model_management as model_management
    model_management.interrupt_current_processing()


def clear_interrupt():
    import ldm_patched.modules.model_management as model_management
    with gpu_lock, model_management.interrupt_processing_mutex:  # waits until a tool that uses the graphics memory is finished
        model_management.interrupt_processing = False


runner = StudioQueue(submit=lambda task: worker.async_tasks.append(task), interrupt=interrupt, reset=clear_interrupt,
                     sort=lambda images, task: images if args_manager.args.disable_enhance_output_sorting else sort_enhance_images(images, task))


def when_free(function):
    """For tools that use the same graphics memory as the images."""
    @functools.wraps(function)
    def wrapped(*args, **kwargs):
        with gpu_lock:
            if runner.active:
                raise gr.Error('Wait until the current images are finished.')
            return function(*args, **kwargs)
    return wrapped


def sort_enhance_images(images, task):
    if not task.should_enhance or len(images) <= task.images_to_enhance_count:
        return images

    sorted_images = []
    walk_index = task.images_to_enhance_count

    for index, enhanced_img in enumerate(images[:task.images_to_enhance_count]):
        sorted_images.append(enhanced_img)
        if index not in task.enhance_stats:
            continue
        target_index = walk_index + task.enhance_stats[index]
        if walk_index < len(images) and target_index <= len(images):
            sorted_images += images[walk_index:target_index]
        walk_index += task.enhance_stats[index]

    return sorted_images


def inpaint_mode_change(mode, inpaint_engine_version):
    assert mode in modules.flags.inpaint_options

    # inpaint_additional_prompt, outpaint_selections, example_inpaint_prompts,
    # inpaint_disable_initial_latent, inpaint_engine,
    # inpaint_strength, inpaint_respective_field

    if mode == modules.flags.inpaint_option_detail:
        return [
            gr.update(visible=True), gr.update(visible=False, value=[]),
            gr.Dataset.update(visible=True, samples=modules.config.example_inpaint_prompts),
            False, 'None', 0.5, 0.0
        ]

    if inpaint_engine_version == 'empty':
        inpaint_engine_version = modules.config.default_inpaint_engine_version

    if mode == modules.flags.inpaint_option_modify:
        return [
            gr.update(visible=True), gr.update(visible=False, value=[]),
            gr.Dataset.update(visible=False, samples=modules.config.example_inpaint_prompts),
            True, inpaint_engine_version, 1.0, 0.0
        ]

    return [
        gr.update(visible=False, value=''), gr.update(visible=True),
        gr.Dataset.update(visible=False, samples=modules.config.example_inpaint_prompts),
        False, inpaint_engine_version, 1.0, 0.618
    ]


reload_javascript()

title = f'Fooocus {fooocus_version.version}'

if isinstance(args_manager.args.preset, str):
    title += ' ' + args_manager.args.preset

# watching a run takes one of these, so a click still gets through while images are being made
shared.gradio_root = gr.Blocks(title=title).queue(concurrency_count=8)

with shared.gradio_root:
    inpaint_engine_state = gr.State('empty')
    gr.HTML(studio.header_html(), elem_id='studio_top')
    note = gr.HTML(elem_id='studio_note')
    workspace = gr.Tabs(elem_id='workspace')
    with workspace, gr.Tab(label='Create', id='create'), gr.Row(elem_id='studio', elem_classes='studio_row'):
        studio_panel = gr.Column(scale=1, elem_id='studio_panel', elem_classes='side_panel')
        with studio_panel:
            with gr.Column(elem_classes='section'):
                on_create = types.SimpleNamespace(project_id=gr.Textbox(visible=False, elem_id='project_id'))
                on_create.choice = gr.Dropdown(label='Project', choices=[pages.NO_PROJECT], value=pages.NO_PROJECT, elem_id='project_choice')
                with gr.Column(visible=False, elem_id='project_tools') as on_create.tools:
                    on_create.mentions = gr.HTML(elem_id='mentions')
                    with gr.Row(elem_id='follow_row'):
                        on_create.follow = gr.Checkbox(label='Carry on from the last picture', value=False, container=False, elem_id='follow',
                                                       info='Keeps surroundings, light and colours')
                        on_create.follow_card = gr.HTML(elem_id='follow_card')
                prompt = gr.Textbox(show_label=False, label='Prompt', placeholder="Describe the image you want", elem_id='positive_prompt',
                                    autofocus=True, lines=3)

                default_prompt = modules.config.default_prompt
                if isinstance(default_prompt, str) and default_prompt != '':
                    shared.gradio_root.load(lambda: default_prompt, outputs=prompt)

                with gr.Row(elem_classes='tools'):
                    improve_button = gr.Button(value='Improve', size='sm', elem_id='improve_button')
                    surprise_button = gr.Button(value='Surprise me', size='sm', elem_id='surprise_button')
                    save_prompt_button = gr.Button(value='Save prompt', size='sm', elem_id='save_prompt_button')
                with gr.Accordion(label='Write or speak in your language', open=False, elem_classes='quiet', elem_id='language_section'):
                    language = gr.Dropdown(label='Language', choices=list(translate.LANGUAGES), value=None, elem_id='language')
                    foreign = gr.Textbox(label='Your words', lines=2, elem_id='foreign')
                    with gr.Row(elem_classes='tools'):
                        gr.HTML('<button type="button" id="speak" class="tool" onclick="studio_speak()">Speak</button>', elem_id='speak_box')
                        translate_button = gr.Button(value='Turn into a prompt', size='sm', elem_id='translate_button')
                    gr.HTML('<p class="quiet_text">Downloads a translator of about 900 MB the first time. Its licence does not allow commercial use. '
                            'Speaking uses the speech service of your browser.</p>')
                with gr.Accordion(label='Mix choices into many pictures', open=False, elem_classes='quiet', elem_id='mixer_section'):
                    choices = gr.Textbox(label='Choices, with a comma between them', lines=1, placeholder='red, blue, green', elem_id='choices')
                    choices_button = gr.Button(value='Add to the prompt', size='sm', elem_id='choices_button')
                    mix_view = gr.HTML(studio.mix_html(''), elem_id='mix_view')
                with gr.Accordion(label='Prompt builder', open=False, elem_classes='quiet'):
                    builder_groups = [gr.CheckboxGroup(label=name, choices=phrases, elem_classes='chips')
                                      for name, phrases in studio.BUILDER.items()]
                    avoid_group = gr.CheckboxGroup(label='Avoid', choices=list(studio.AVOID), elem_classes='chips')
                with gr.Accordion(label='Saved prompts', open=False, elem_classes='quiet'):
                    saved_prompts = gr.Dropdown(label='Choose one to use it', choices=[], value=None, elem_id='saved_prompts')
                    delete_prompt_button = gr.Button(value='Delete this prompt', size='sm', elem_id='delete_prompt_button')
                with gr.Accordion(label='Several prompts at once', open=False, elem_classes='quiet'):
                    prompt_queue = gr.Textbox(label='One prompt per line', lines=4,
                                              info='When filled in, these run one after another instead of the prompt above')

            with gr.Column(elem_classes='section'):
                look = gr.Radio(label='Look', choices=list(studio.LOOKS), value=studio.look_name(modules.config.default_styles),
                                elem_id='look')
                own_looks = gr.HTML(elem_id='own_looks')
                with gr.Row(visible=False, elem_classes='tools') as look_tools:
                    delete_look_button = gr.Button(value='Delete this look', size='sm', elem_id='delete_look')
                look_pick, look_chosen = pages.command_box('look_pick'), gr.Textbox(visible=False)
                with gr.Accordion(label='Compare looks side by side', open=False, elem_classes='quiet'):
                    compare_looks = gr.CheckboxGroup(label='One image in each look, all with the same seed', choices=list(studio.LOOKS),
                                                     elem_id='compare_looks', elem_classes='chips')
                with gr.Accordion(label='Model', open=False, elem_classes='quiet', elem_id='model_section'):
                    model_card = gr.Radio(label='What the pictures are made with', choices=studio.model_choices(), elem_id='model_cards',
                                          value=studio.model_card(modules.config.default_base_model_name, modules.config.default_performance),
                                          info='A model you have not used yet is downloaded first, about 6.5 GB')
                    with gr.Accordion(label='Add a model from a link', open=False, elem_classes='quiet', elem_id='link_section'):
                        model_link = gr.Textbox(label='Link from civitai.com or huggingface.co', lines=1, max_lines=1, elem_id='model_link',
                                                info='SDXL models and LoRAs, as safetensors files')
                        model_key = gr.Textbox(label='Your Civitai key (only if Civitai asks for it, it is not saved)', type='password', lines=1, max_lines=1, elem_id='model_key')
                        earlier_models = gr.Dropdown(label='Added earlier', choices=[], value=None, visible=False, elem_id='earlier_models')
                        model_link_button = gr.Button(value='Add model', size='sm', elem_id='model_link_button')
                        model_status = gr.HTML(elem_id='model_status')

            with gr.Column(elem_classes='section'):
                studio_image = grh.Image(label='Start from an image (optional)', source='upload', type='numpy', height=200,
                                         elem_id='studio_image')
                with gr.Column(visible=False, elem_id='studio_actions') as studio_actions:
                    image_action = gr.Radio(label='What should happen with it', choices=studio.ACTIONS,
                                            value=studio.VARIATIONS, elem_id='image_action')
                    image_option = gr.Radio(label='How', choices=studio.option_choices(studio.VARIATIONS),
                                            value=studio.option_choices(studio.VARIATIONS)[0], elem_id='image_option', elem_classes='segments')
                    image_hint = gr.Markdown(studio.HINTS[studio.VARIATIONS], elem_id='image_hint')
                    with gr.Row(elem_classes='tools'):
                        describe_quick_button = gr.Button(value='Describe as prompt', size='sm', elem_id='describe_quick_button')
                        cut_out_button = gr.Button(value='Remove background', size='sm', elem_id='cut_out_button')
                with gr.Accordion(label='Many images at once', open=False, elem_classes='quiet'):
                    batch_files = gr.File(label='Runs the chosen action on every image', file_count='multiple',
                                          file_types=['image'], elem_id='batch_files')
                with gr.Accordion(label='Draw a sketch', open=False, elem_classes='quiet', elem_id='sketch_section'):
                    sketch = grh.Image(label='Sketch', show_label=False, source='canvas', tool='color-sketch', type='numpy', height=300,
                                       shape=(768, 768), brush_radius=8, elem_id='sketch')
                    sketch_button = gr.Button(value='Use my sketch', size='sm', elem_id='sketch_button')

            with gr.Column(elem_classes='section'):
                size_preset = gr.Radio(label='Shape', choices=studio.size_choices(),
                                       value=studio.size_name(modules.config.default_aspect_ratio), elem_id='size_preset')
                seamless = gr.Checkbox(label='Seamless pattern', value=False, container=False, elem_id='seamless',
                                       info='Repeats without visible edges, for fabric, wallpaper or games')
                performance_selection = gr.Radio(label='Speed or quality',
                                                 choices=flags.Performance.values(),
                                                 value=modules.config.default_performance,
                                                 elem_id='performance', elem_classes=['performance_selection', 'segments'])
                image_number = gr.Slider(label='Number of images', minimum=1, maximum=modules.config.default_max_image_number, step=1, value=modules.config.default_image_number)

            with gr.Row(elem_classes='advanced_check_row'):
                input_image_checkbox = gr.Checkbox(label='All image tools', value=modules.config.default_image_prompt_checkbox, container=False, elem_classes='min_check')
                enhance_checkbox = gr.Checkbox(label='Enhance', value=modules.config.default_enhance_checkbox, container=False, elem_classes='min_check')
                advanced_checkbox = gr.Checkbox(label='Settings', value=modules.config.default_advanced_checkbox, container=False, elem_classes='min_check')
            with gr.Row(visible=modules.config.default_image_prompt_checkbox, elem_id='image_tools') as image_input_panel:
                with gr.Tabs(selected=modules.config.default_selected_image_input_tab_id) as image_input_tabs:
                    with gr.Tab(label='Upscale or Variation', id='uov_tab') as uov_tab:
                        with gr.Row():
                            with gr.Column():
                                uov_input_image = grh.Image(label='Image', source='upload', type='numpy', show_label=False)
                            with gr.Column():
                                uov_method = gr.Radio(label='Upscale or Variation:', choices=flags.uov_list, value=modules.config.default_uov_method)
                                gr.HTML('<a href="https://github.com/lllyasviel/Fooocus/discussions/390" target="_blank">\U0001F4D4 Documentation</a>')
                    with gr.Tab(label='Image Prompt', id='ip_tab') as ip_tab:
                        with gr.Row():
                            ip_images = []
                            ip_types = []
                            ip_stops = []
                            ip_weights = []
                            ip_ctrls = []
                            ip_ad_cols = []
                            for image_count in range(modules.config.default_controlnet_image_count):
                                image_count += 1
                                with gr.Column():
                                    ip_image = grh.Image(label='Image', source='upload', type='numpy', show_label=False, height=300, value=modules.config.default_ip_images[image_count])
                                    ip_images.append(ip_image)
                                    ip_ctrls.append(ip_image)
                                    with gr.Column(visible=modules.config.default_image_prompt_advanced_checkbox) as ad_col:
                                        with gr.Row():
                                            ip_stop = gr.Slider(label='Stop At', minimum=0.0, maximum=1.0, step=0.001, value=modules.config.default_ip_stop_ats[image_count])
                                            ip_stops.append(ip_stop)
                                            ip_ctrls.append(ip_stop)

                                            ip_weight = gr.Slider(label='Weight', minimum=0.0, maximum=2.0, step=0.001, value=modules.config.default_ip_weights[image_count])
                                            ip_weights.append(ip_weight)
                                            ip_ctrls.append(ip_weight)

                                        ip_type = gr.Radio(label='Type', choices=flags.ip_list, value=modules.config.default_ip_types[image_count], container=False)
                                        ip_types.append(ip_type)
                                        ip_ctrls.append(ip_type)

                                        ip_type.change(lambda x: flags.default_parameters[x], inputs=[ip_type], outputs=[ip_stop, ip_weight], queue=False, show_progress=False)
                                    ip_ad_cols.append(ad_col)
                        ip_advanced = gr.Checkbox(label='Advanced', value=modules.config.default_image_prompt_advanced_checkbox, container=False)
                        gr.HTML('* \"Image Prompt\" is powered by Fooocus Image Mixture Engine (v1.0.1). <a href="https://github.com/lllyasviel/Fooocus/discussions/557" target="_blank">\U0001F4D4 Documentation</a>')

                        def ip_advance_checked(x):
                            return [gr.update(visible=x)] * len(ip_ad_cols) + \
                                [flags.default_ip] * len(ip_types) + \
                                [flags.default_parameters[flags.default_ip][0]] * len(ip_stops) + \
                                [flags.default_parameters[flags.default_ip][1]] * len(ip_weights)

                        ip_advanced.change(ip_advance_checked, inputs=ip_advanced,
                                           outputs=ip_ad_cols + ip_types + ip_stops + ip_weights,
                                           queue=False, show_progress=False)

                    with gr.Tab(label='Inpaint or Outpaint', id='inpaint_tab') as inpaint_tab:
                        with gr.Row():
                            with gr.Column():
                                inpaint_input_image = grh.Image(label='Image', source='upload', type='numpy', tool='sketch', height=500, brush_color="#FFFFFF", elem_id='inpaint_canvas', show_label=False)
                                inpaint_advanced_masking_checkbox = gr.Checkbox(label='Enable Advanced Masking Features', value=modules.config.default_inpaint_advanced_masking_checkbox)
                                inpaint_mode = gr.Dropdown(choices=modules.flags.inpaint_options, value=modules.config.default_inpaint_method, label='Method')
                                inpaint_additional_prompt = gr.Textbox(placeholder="Describe what you want to inpaint.", elem_id='inpaint_additional_prompt', label='Inpaint Additional Prompt', visible=False)
                                outpaint_selections = gr.CheckboxGroup(choices=['Left', 'Right', 'Top', 'Bottom'], value=[], label='Outpaint Direction')
                                example_inpaint_prompts = gr.Dataset(samples=modules.config.example_inpaint_prompts,
                                                                     label='Additional Prompt Quick List',
                                                                     components=[inpaint_additional_prompt],
                                                                     visible=False)
                                gr.HTML('* Powered by Fooocus Inpaint Engine <a href="https://github.com/lllyasviel/Fooocus/discussions/414" target="_blank">\U0001F4D4 Documentation</a>')
                                example_inpaint_prompts.click(lambda x: x[0], inputs=example_inpaint_prompts, outputs=inpaint_additional_prompt, show_progress=False, queue=False)

                            with gr.Column(visible=modules.config.default_inpaint_advanced_masking_checkbox) as inpaint_mask_generation_col:
                                inpaint_mask_image = grh.Image(label='Mask Upload', source='upload', type='numpy', tool='sketch', height=500, brush_color="#FFFFFF", mask_opacity=1, elem_id='inpaint_mask_canvas')
                                invert_mask_checkbox = gr.Checkbox(label='Invert Mask When Generating', value=modules.config.default_invert_mask_checkbox)
                                inpaint_mask_model = gr.Dropdown(label='Mask generation model',
                                                                 choices=flags.inpaint_mask_models,
                                                                 value=modules.config.default_inpaint_mask_model)
                                inpaint_mask_cloth_category = gr.Dropdown(label='Cloth category',
                                                             choices=flags.inpaint_mask_cloth_category,
                                                             value=modules.config.default_inpaint_mask_cloth_category,
                                                             visible=False)
                                inpaint_mask_dino_prompt_text = gr.Textbox(label='Detection prompt', value='', visible=False, info='Use singular whenever possible', placeholder='Describe what you want to detect.')
                                example_inpaint_mask_dino_prompt_text = gr.Dataset(
                                    samples=modules.config.example_enhance_detection_prompts,
                                    label='Detection Prompt Quick List',
                                    components=[inpaint_mask_dino_prompt_text],
                                    visible=modules.config.default_inpaint_mask_model == 'sam')
                                example_inpaint_mask_dino_prompt_text.click(lambda x: x[0],
                                                                            inputs=example_inpaint_mask_dino_prompt_text,
                                                                            outputs=inpaint_mask_dino_prompt_text,
                                                                            show_progress=False, queue=False)

                                with gr.Accordion("Advanced options", visible=False, open=False) as inpaint_mask_advanced_options:
                                    inpaint_mask_sam_model = gr.Dropdown(label='SAM model', choices=flags.inpaint_mask_sam_model, value=modules.config.default_inpaint_mask_sam_model)
                                    inpaint_mask_box_threshold = gr.Slider(label="Box Threshold", minimum=0.0, maximum=1.0, value=0.3, step=0.05)
                                    inpaint_mask_text_threshold = gr.Slider(label="Text Threshold", minimum=0.0, maximum=1.0, value=0.25, step=0.05)
                                    inpaint_mask_sam_max_detections = gr.Slider(label="Maximum number of detections", info="Set to 0 to detect all", minimum=0, maximum=10, value=modules.config.default_sam_max_detections, step=1, interactive=True)
                                generate_mask_button = gr.Button(value='Generate mask from image')

                                def generate_mask(image, mask_model, cloth_category, dino_prompt_text, sam_model, box_threshold, text_threshold, sam_max_detections, dino_erode_or_dilate, dino_debug):
                                    from extras.inpaint_mask import generate_mask_from_image

                                    extras = {}
                                    sam_options = None
                                    if mask_model == 'u2net_cloth_seg':
                                        extras['cloth_category'] = cloth_category
                                    elif mask_model == 'sam':
                                        sam_options = SAMOptions(
                                            dino_prompt=dino_prompt_text,
                                            dino_box_threshold=box_threshold,
                                            dino_text_threshold=text_threshold,
                                            dino_erode_or_dilate=dino_erode_or_dilate,
                                            dino_debug=dino_debug,
                                            max_detections=sam_max_detections,
                                            model_type=sam_model
                                        )

                                    mask, _, _, _ = generate_mask_from_image(image, mask_model, extras, sam_options)

                                    return mask


                                inpaint_mask_model.change(lambda x: [gr.update(visible=x == 'u2net_cloth_seg')] +
                                                                    [gr.update(visible=x == 'sam')] * 2 +
                                                                    [gr.Dataset.update(visible=x == 'sam',
                                                                                       samples=modules.config.example_enhance_detection_prompts)],
                                                          inputs=inpaint_mask_model,
                                                          outputs=[inpaint_mask_cloth_category,
                                                                   inpaint_mask_dino_prompt_text,
                                                                   inpaint_mask_advanced_options,
                                                                   example_inpaint_mask_dino_prompt_text],
                                                          queue=False, show_progress=False)

                    with gr.Tab(label='Describe', id='describe_tab') as describe_tab:
                        with gr.Row():
                            with gr.Column():
                                describe_input_image = grh.Image(label='Image', source='upload', type='numpy', show_label=False)
                            with gr.Column():
                                describe_methods = gr.CheckboxGroup(
                                    label='Content Type',
                                    choices=flags.describe_types,
                                    value=modules.config.default_describe_content_type)
                                describe_apply_styles = gr.Checkbox(label='Apply Styles', value=modules.config.default_describe_apply_prompts_checkbox)
                                describe_btn = gr.Button(value='Describe this Image into Prompt')
                                describe_image_size = gr.Textbox(label='Image Size and Recommended Size', elem_id='describe_image_size', visible=False)
                                gr.HTML('<a href="https://github.com/lllyasviel/Fooocus/discussions/1363" target="_blank">\U0001F4D4 Documentation</a>')

                                def trigger_show_image_properties(image):
                                    value = modules.util.get_image_size_info(image, modules.flags.sdxl_aspect_ratios)
                                    return gr.update(value=value, visible=True)

                                describe_input_image.upload(trigger_show_image_properties, inputs=describe_input_image,
                                                            outputs=describe_image_size, show_progress=False, queue=False)

                    with gr.Tab(label='Enhance', id='enhance_tab') as enhance_tab:
                        with gr.Row():
                            with gr.Column():
                                enhance_input_image = grh.Image(label='Use with Enhance, skips image generation', source='upload', type='numpy')
                                gr.HTML('<a href="https://github.com/lllyasviel/Fooocus/discussions/3281" target="_blank">\U0001F4D4 Documentation</a>')

                    with gr.Tab(label='Metadata', id='metadata_tab') as metadata_tab:
                        with gr.Column():
                            metadata_input_image = grh.Image(label='For images created by Fooocus', source='upload', type='pil')
                            metadata_json = gr.JSON(label='Metadata')
                            metadata_import_button = gr.Button(value='Apply Metadata')

                        def trigger_metadata_preview(file):
                            parameters, metadata_scheme = modules.meta_parser.read_info_from_image(file)

                            results = {}
                            if parameters is not None:
                                results['parameters'] = parameters

                            if isinstance(metadata_scheme, flags.MetadataScheme):
                                results['metadata_scheme'] = metadata_scheme.value

                            return results

                        metadata_input_image.upload(trigger_metadata_preview, inputs=metadata_input_image,
                                                    outputs=metadata_json, queue=False, show_progress=True)

            with gr.Row(visible=modules.config.default_enhance_checkbox) as enhance_input_panel:
                with gr.Tabs():
                    with gr.Tab(label='Upscale or Variation'):
                        with gr.Row():
                            with gr.Column():
                                enhance_uov_method = gr.Radio(label='Upscale or Variation:', choices=flags.uov_list,
                                                              value=modules.config.default_enhance_uov_method)
                                enhance_uov_processing_order = gr.Radio(label='Order of Processing',
                                                                        info='Use before to enhance small details and after to enhance large areas.',
                                                                        choices=flags.enhancement_uov_processing_order,
                                                                        value=modules.config.default_enhance_uov_processing_order)
                                enhance_uov_prompt_type = gr.Radio(label='Prompt',
                                                                   info='Choose which prompt to use for Upscale or Variation.',
                                                                   choices=flags.enhancement_uov_prompt_types,
                                                                   value=modules.config.default_enhance_uov_prompt_type,
                                                                   visible=modules.config.default_enhance_uov_processing_order == flags.enhancement_uov_after)

                                enhance_uov_processing_order.change(lambda x: gr.update(visible=x == flags.enhancement_uov_after),
                                                                    inputs=enhance_uov_processing_order,
                                                                    outputs=enhance_uov_prompt_type,
                                                                    queue=False, show_progress=False)
                                gr.HTML('<a href="https://github.com/lllyasviel/Fooocus/discussions/3281" target="_blank">\U0001F4D4 Documentation</a>')
                    enhance_ctrls = []
                    enhance_inpaint_mode_ctrls = []
                    enhance_inpaint_engine_ctrls = []
                    enhance_inpaint_update_ctrls = []
                    for index in range(modules.config.default_enhance_tabs):
                        with gr.Tab(label=f'#{index + 1}') as enhance_tab_item:
                            enhance_enabled = gr.Checkbox(label='Enable', value=False, elem_classes='min_check',
                                                          container=False)

                            enhance_mask_dino_prompt_text = gr.Textbox(label='Detection prompt',
                                                                       info='Use singular whenever possible',
                                                                       placeholder='Describe what you want to detect.',
                                                                       interactive=True,
                                                                       visible=modules.config.default_enhance_inpaint_mask_model == 'sam')
                            example_enhance_mask_dino_prompt_text = gr.Dataset(
                                samples=modules.config.example_enhance_detection_prompts,
                                label='Detection Prompt Quick List',
                                components=[enhance_mask_dino_prompt_text],
                                visible=modules.config.default_enhance_inpaint_mask_model == 'sam')
                            example_enhance_mask_dino_prompt_text.click(lambda x: x[0],
                                                                        inputs=example_enhance_mask_dino_prompt_text,
                                                                        outputs=enhance_mask_dino_prompt_text,
                                                                        show_progress=False, queue=False)

                            enhance_prompt = gr.Textbox(label="Enhancement positive prompt",
                                                        placeholder="Uses original prompt instead if empty.",
                                                        elem_id='enhance_prompt')
                            enhance_negative_prompt = gr.Textbox(label="Enhancement negative prompt",
                                                                 placeholder="Uses original negative prompt instead if empty.",
                                                                 elem_id='enhance_negative_prompt')

                            with gr.Accordion("Detection", open=False):
                                enhance_mask_model = gr.Dropdown(label='Mask generation model',
                                                                 choices=flags.inpaint_mask_models,
                                                                 value=modules.config.default_enhance_inpaint_mask_model)
                                enhance_mask_cloth_category = gr.Dropdown(label='Cloth category',
                                                                          choices=flags.inpaint_mask_cloth_category,
                                                                          value=modules.config.default_inpaint_mask_cloth_category,
                                                                          visible=modules.config.default_enhance_inpaint_mask_model == 'u2net_cloth_seg',
                                                                          interactive=True)

                                with gr.Accordion("SAM Options",
                                                  visible=modules.config.default_enhance_inpaint_mask_model == 'sam',
                                                  open=False) as sam_options:
                                    enhance_mask_sam_model = gr.Dropdown(label='SAM model',
                                                                         choices=flags.inpaint_mask_sam_model,
                                                                         value=modules.config.default_inpaint_mask_sam_model,
                                                                         interactive=True)
                                    enhance_mask_box_threshold = gr.Slider(label="Box Threshold", minimum=0.0,
                                                                           maximum=1.0, value=0.3, step=0.05,
                                                                           interactive=True)
                                    enhance_mask_text_threshold = gr.Slider(label="Text Threshold", minimum=0.0,
                                                                            maximum=1.0, value=0.25, step=0.05,
                                                                            interactive=True)
                                    enhance_mask_sam_max_detections = gr.Slider(label="Maximum number of detections",
                                                                                info="Set to 0 to detect all",
                                                                                minimum=0, maximum=10,
                                                                                value=modules.config.default_sam_max_detections,
                                                                                step=1, interactive=True)

                            with gr.Accordion("Inpaint", visible=True, open=False):
                                enhance_inpaint_mode = gr.Dropdown(choices=modules.flags.inpaint_options,
                                                                   value=modules.config.default_inpaint_method,
                                                                   label='Method', interactive=True)
                                enhance_inpaint_disable_initial_latent = gr.Checkbox(
                                    label='Disable initial latent in inpaint', value=False)
                                enhance_inpaint_engine = gr.Dropdown(label='Inpaint Engine',
                                                                     value=modules.config.default_inpaint_engine_version,
                                                                     choices=flags.inpaint_engine_versions,
                                                                     info='Version of Fooocus inpaint model. If set, use performance Quality or Speed (no performance LoRAs) for best results.')
                                enhance_inpaint_strength = gr.Slider(label='Inpaint Denoising Strength',
                                                                     minimum=0.0, maximum=1.0, step=0.001,
                                                                     value=1.0,
                                                                     info='Same as the denoising strength in A1111 inpaint. '
                                                                          'Only used in inpaint, not used in outpaint. '
                                                                          '(Outpaint always use 1.0)')
                                enhance_inpaint_respective_field = gr.Slider(label='Inpaint Respective Field',
                                                                             minimum=0.0, maximum=1.0, step=0.001,
                                                                             value=0.618,
                                                                             info='The area to inpaint. '
                                                                                  'Value 0 is same as "Only Masked" in A1111. '
                                                                                  'Value 1 is same as "Whole Image" in A1111. '
                                                                                  'Only used in inpaint, not used in outpaint. '
                                                                                  '(Outpaint always use 1.0)')
                                enhance_inpaint_erode_or_dilate = gr.Slider(label='Mask Erode or Dilate',
                                                                            minimum=-64, maximum=64, step=1, value=0,
                                                                            info='Positive value will make white area in the mask larger, '
                                                                                 'negative value will make white area smaller. '
                                                                                 '(default is 0, always processed before any mask invert)')
                                enhance_mask_invert = gr.Checkbox(label='Invert Mask', value=False)

                            gr.HTML('<a href="https://github.com/lllyasviel/Fooocus/discussions/3281" target="_blank">\U0001F4D4 Documentation</a>')

                        enhance_ctrls += [
                            enhance_enabled,
                            enhance_mask_dino_prompt_text,
                            enhance_prompt,
                            enhance_negative_prompt,
                            enhance_mask_model,
                            enhance_mask_cloth_category,
                            enhance_mask_sam_model,
                            enhance_mask_text_threshold,
                            enhance_mask_box_threshold,
                            enhance_mask_sam_max_detections,
                            enhance_inpaint_disable_initial_latent,
                            enhance_inpaint_engine,
                            enhance_inpaint_strength,
                            enhance_inpaint_respective_field,
                            enhance_inpaint_erode_or_dilate,
                            enhance_mask_invert
                        ]

                        enhance_inpaint_mode_ctrls += [enhance_inpaint_mode]
                        enhance_inpaint_engine_ctrls += [enhance_inpaint_engine]

                        enhance_inpaint_update_ctrls += [[
                            enhance_inpaint_mode, enhance_inpaint_disable_initial_latent, enhance_inpaint_engine,
                            enhance_inpaint_strength, enhance_inpaint_respective_field
                        ]]

                        enhance_inpaint_mode.change(inpaint_mode_change, inputs=[enhance_inpaint_mode, inpaint_engine_state], outputs=[
                            inpaint_additional_prompt, outpaint_selections, example_inpaint_prompts,
                            enhance_inpaint_disable_initial_latent, enhance_inpaint_engine,
                            enhance_inpaint_strength, enhance_inpaint_respective_field
                        ], show_progress=False, queue=False)

                        enhance_mask_model.change(
                            lambda x: [gr.update(visible=x == 'u2net_cloth_seg')] +
                                      [gr.update(visible=x == 'sam')] * 2 +
                                      [gr.Dataset.update(visible=x == 'sam',
                                                         samples=modules.config.example_enhance_detection_prompts)],
                            inputs=enhance_mask_model,
                            outputs=[enhance_mask_cloth_category, enhance_mask_dino_prompt_text, sam_options,
                                     example_enhance_mask_dino_prompt_text],
                            queue=False, show_progress=False)

            switch_js = "(x) => {if(x){viewer_to_bottom(100);viewer_to_bottom(500);}else{viewer_to_top();} return x;}"
            down_js = "() => {viewer_to_bottom();}"

            input_image_checkbox.change(lambda x: gr.update(visible=x), inputs=input_image_checkbox,
                                        outputs=image_input_panel, queue=False, show_progress=False, _js=switch_js)
            ip_advanced.change(lambda: None, queue=False, show_progress=False, _js=down_js)

            current_tab = gr.Textbox(value='uov', visible=False)
            uov_tab.select(lambda: 'uov', outputs=current_tab, queue=False, _js=down_js, show_progress=False)
            inpaint_tab.select(lambda: 'inpaint', outputs=current_tab, queue=False, _js=down_js, show_progress=False)
            ip_tab.select(lambda: 'ip', outputs=current_tab, queue=False, _js=down_js, show_progress=False)
            describe_tab.select(lambda: 'desc', outputs=current_tab, queue=False, _js=down_js, show_progress=False)
            enhance_tab.select(lambda: 'enhance', outputs=current_tab, queue=False, _js=down_js, show_progress=False)
            metadata_tab.select(lambda: 'metadata', outputs=current_tab, queue=False, _js=down_js, show_progress=False)
            enhance_checkbox.change(lambda x: gr.update(visible=x), inputs=enhance_checkbox,
                                        outputs=enhance_input_panel, queue=False, show_progress=False, _js=switch_js)

        with studio_panel, gr.Column(visible=modules.config.default_advanced_checkbox) as advanced_column:
            with gr.Tab(label='Settings'):
                if not args_manager.args.disable_preset_selection:
                    preset_selection = gr.Dropdown(label='Preset',
                                                   choices=modules.config.available_presets,
                                                   value=args_manager.args.preset if args_manager.args.preset else "initial",
                                                   interactive=True)

                with gr.Accordion(label='Aspect Ratios', open=False, elem_id='aspect_ratios_accordion', elem_classes='quiet') as aspect_ratios_accordion:
                    aspect_ratios_selection = gr.Radio(label='Aspect Ratios', show_label=False,
                                                       choices=modules.config.available_aspect_ratios_labels,
                                                       value=modules.config.default_aspect_ratio,
                                                       info='width × height',
                                                       elem_classes='aspect_ratios')

                    aspect_ratios_selection.change(lambda x: None, inputs=aspect_ratios_selection, queue=False, show_progress=False, _js='(x)=>{refresh_aspect_ratios_label(x);}')
                    shared.gradio_root.load(lambda x: None, inputs=aspect_ratios_selection, queue=False, show_progress=False, _js='(x)=>{refresh_aspect_ratios_label(x);}')

                output_format = gr.Radio(label='Output Format',
                                         choices=flags.OutputFormat.list(),
                                         value=modules.config.default_output_format)

                negative_prompt = gr.Textbox(label='Negative Prompt', show_label=True, placeholder="Type prompt here.",
                                             info='Describing what you do not want to see.', lines=2,
                                             elem_id='negative_prompt',
                                             value=modules.config.default_prompt_negative)
                seed_random = gr.Checkbox(label='Random', value=True)
                image_seed = gr.Textbox(label='Seed', value=0, max_lines=1, visible=False) # workaround for https://github.com/gradio-app/gradio/issues/5354

                def random_checked(r):
                    return gr.update(visible=not r)

                def refresh_seed(r, seed_string):
                    if r:
                        return random.randint(constants.MIN_SEED, constants.MAX_SEED)
                    else:
                        try:
                            seed_value = int(seed_string)
                            if constants.MIN_SEED <= seed_value <= constants.MAX_SEED:
                                return seed_value
                        except ValueError:
                            pass
                        return random.randint(constants.MIN_SEED, constants.MAX_SEED)

                seed_random.change(random_checked, inputs=[seed_random], outputs=[image_seed],
                                   queue=False, show_progress=False)

                def update_history_link():
                    if args_manager.args.disable_image_log:
                        return gr.update(value='')

                    return gr.update(value=f'<a href="file={get_current_html_path(output_format)}" target="_blank">Open the full history log</a>')

                history_link = gr.HTML()
                shared.gradio_root.load(update_history_link, outputs=history_link, queue=False, show_progress=False)

            with gr.Tab(label='Styles', elem_classes=['style_selections_tab']):
                style_sorter.try_load_sorted_styles(
                    style_names=legal_style_names,
                    default_selected=modules.config.default_styles)

                style_search_bar = gr.Textbox(show_label=False, container=False,
                                              placeholder="\U0001F50E Type here to search styles ...",
                                              value="",
                                              label='Search Styles')
                style_selections = gr.CheckboxGroup(show_label=False, container=False,
                                                    choices=copy.deepcopy(style_sorter.all_styles),
                                                    value=copy.deepcopy(modules.config.default_styles),
                                                    label='Selected Styles',
                                                    elem_classes=['style_selections'])
                gradio_receiver_style_selections = gr.Textbox(elem_id='gradio_receiver_style_selections', visible=False)

                shared.gradio_root.load(lambda: gr.update(choices=copy.deepcopy(style_sorter.all_styles)),
                                        outputs=style_selections)

                style_search_bar.change(style_sorter.search_styles,
                                        inputs=[style_selections, style_search_bar],
                                        outputs=style_selections,
                                        queue=False,
                                        show_progress=False).then(
                    lambda: None, _js='()=>{refresh_style_localization();}')

                gradio_receiver_style_selections.input(style_sorter.sort_styles,
                                                       inputs=style_selections,
                                                       outputs=style_selections,
                                                       queue=False,
                                                       show_progress=False).then(
                    lambda: None, _js='()=>{refresh_style_localization();}')

            with gr.Tab(label='Models'):
                with gr.Group():
                    with gr.Row():
                        base_model = gr.Dropdown(label='Base Model (SDXL only)', choices=modules.config.model_filenames, value=modules.config.default_base_model_name, show_label=True)
                        refiner_model = gr.Dropdown(label='Refiner (SDXL or SD 1.5)', choices=['None'] + modules.config.model_filenames, value=modules.config.default_refiner_model_name, show_label=True)

                    refiner_switch = gr.Slider(label='Refiner Switch At', minimum=0.1, maximum=1.0, step=0.0001,
                                               info='Use 0.4 for SD1.5 realistic models; '
                                                    'or 0.667 for SD1.5 anime models; '
                                                    'or 0.8 for XL-refiners; '
                                                    'or any value for switching two SDXL models.',
                                               value=modules.config.default_refiner_switch,
                                               visible=modules.config.default_refiner_model_name != 'None')

                    refiner_model.change(lambda x: gr.update(visible=x != 'None'),
                                         inputs=refiner_model, outputs=refiner_switch, show_progress=False, queue=False)

                with gr.Group():
                    lora_ctrls = []

                    for i, (enabled, filename, weight) in enumerate(modules.config.default_loras):
                        with gr.Row():
                            lora_enabled = gr.Checkbox(label='Enable', value=enabled,
                                                       elem_classes=['lora_enable', 'min_check'], scale=1)
                            lora_model = gr.Dropdown(label=f'LoRA {i + 1}',
                                                     choices=['None'] + modules.config.lora_filenames, value=filename,
                                                     elem_classes='lora_model', scale=5)
                            lora_weight = gr.Slider(label='Weight', minimum=modules.config.default_loras_min_weight,
                                                    maximum=modules.config.default_loras_max_weight, step=0.01, value=weight,
                                                    elem_classes='lora_weight', scale=5)
                            lora_ctrls += [lora_enabled, lora_model, lora_weight]

                with gr.Row():
                    refresh_files = gr.Button(label='Refresh', value='\U0001f504 Refresh All Files', variant='secondary', elem_classes='refresh_button')
            with gr.Tab(label='Advanced'):
                guidance_scale = gr.Slider(label='Guidance Scale', minimum=1.0, maximum=30.0, step=0.01,
                                           value=modules.config.default_cfg_scale,
                                           info='Higher value means style is cleaner, vivider, and more artistic.')
                sharpness = gr.Slider(label='Image Sharpness', minimum=0.0, maximum=30.0, step=0.001,
                                      value=modules.config.default_sample_sharpness,
                                      info='Higher value means image and texture are sharper.')
                gr.HTML('<a href="https://github.com/lllyasviel/Fooocus/discussions/117" target="_blank">\U0001F4D4 Documentation</a>')
                dev_mode = gr.Checkbox(label='Developer Debug Mode', value=modules.config.default_developer_debug_mode_checkbox, container=False)

                with gr.Column(visible=modules.config.default_developer_debug_mode_checkbox) as dev_tools:
                    with gr.Tab(label='Debug Tools'):
                        adm_scaler_positive = gr.Slider(label='Positive ADM Guidance Scaler', minimum=0.1, maximum=3.0,
                                                        step=0.001, value=1.5, info='The scaler multiplied to positive ADM (use 1.0 to disable). ')
                        adm_scaler_negative = gr.Slider(label='Negative ADM Guidance Scaler', minimum=0.1, maximum=3.0,
                                                        step=0.001, value=0.8, info='The scaler multiplied to negative ADM (use 1.0 to disable). ')
                        adm_scaler_end = gr.Slider(label='ADM Guidance End At Step', minimum=0.0, maximum=1.0,
                                                   step=0.001, value=0.3,
                                                   info='When to end the guidance from positive/negative ADM. ')

                        refiner_swap_method = gr.Dropdown(label='Refiner swap method', value=flags.refiner_swap_method,
                                                          choices=['joint', 'separate', 'vae'])

                        adaptive_cfg = gr.Slider(label='CFG Mimicking from TSNR', minimum=1.0, maximum=30.0, step=0.01,
                                                 value=modules.config.default_cfg_tsnr,
                                                 info='Enabling Fooocus\'s implementation of CFG mimicking for TSNR '
                                                      '(effective when real CFG > mimicked CFG).')
                        clip_skip = gr.Slider(label='CLIP Skip', minimum=1, maximum=flags.clip_skip_max, step=1,
                                                 value=modules.config.default_clip_skip,
                                                 info='Bypass CLIP layers to avoid overfitting (use 1 to not skip any layers, 2 is recommended).')
                        sampler_name = gr.Dropdown(label='Sampler', choices=flags.sampler_list,
                                                   value=modules.config.default_sampler)
                        scheduler_name = gr.Dropdown(label='Scheduler', choices=flags.scheduler_list,
                                                     value=modules.config.default_scheduler)
                        vae_name = gr.Dropdown(label='VAE', choices=[modules.flags.default_vae] + modules.config.vae_filenames,
                                                     value=modules.config.default_vae, show_label=True)

                        generate_image_grid = gr.Checkbox(label='Generate Image Grid for Each Batch',
                                                          info='(Experimental) This may cause performance problems on some computers and certain internet conditions.',
                                                          value=False)

                        overwrite_step = gr.Slider(label='Forced Overwrite of Sampling Step',
                                                   minimum=-1, maximum=200, step=1,
                                                   value=modules.config.default_overwrite_step,
                                                   info='Set as -1 to disable. For developer debugging.')
                        overwrite_switch = gr.Slider(label='Forced Overwrite of Refiner Switch Step',
                                                     minimum=-1, maximum=200, step=1,
                                                     value=modules.config.default_overwrite_switch,
                                                     info='Set as -1 to disable. For developer debugging.')
                        overwrite_width = gr.Slider(label='Forced Overwrite of Generating Width',
                                                    minimum=-1, maximum=2048, step=1, value=-1,
                                                    info='Set as -1 to disable. For developer debugging. '
                                                         'Results will be worse for non-standard numbers that SDXL is not trained on.')
                        overwrite_height = gr.Slider(label='Forced Overwrite of Generating Height',
                                                     minimum=-1, maximum=2048, step=1, value=-1,
                                                     info='Set as -1 to disable. For developer debugging. '
                                                          'Results will be worse for non-standard numbers that SDXL is not trained on.')
                        overwrite_vary_strength = gr.Slider(label='Forced Overwrite of Denoising Strength of "Vary"',
                                                            minimum=-1, maximum=1.0, step=0.001, value=-1,
                                                            info='Set as negative number to disable. For developer debugging.')
                        overwrite_upscale_strength = gr.Slider(label='Forced Overwrite of Denoising Strength of "Upscale"',
                                                               minimum=-1, maximum=1.0, step=0.001,
                                                               value=modules.config.default_overwrite_upscale,
                                                               info='Set as negative number to disable. For developer debugging.')

                        disable_preview = gr.Checkbox(label='Disable Preview', value=modules.config.default_black_out_nsfw,
                                                      interactive=not modules.config.default_black_out_nsfw,
                                                      info='Disable preview during generation.')
                        disable_intermediate_results = gr.Checkbox(label='Disable Intermediate Results',
                                                      value=flags.Performance.has_restricted_features(modules.config.default_performance),
                                                      info='Disable intermediate results during generation, only show final gallery.')

                        disable_seed_increment = gr.Checkbox(label='Disable seed increment',
                                                             info='Disable automatic seed increment when image number is > 1.',
                                                             value=False)
                        read_wildcards_in_order = gr.Checkbox(label="Read wildcards in order", value=False)

                        black_out_nsfw = gr.Checkbox(label='Black Out NSFW', value=modules.config.default_black_out_nsfw,
                                                     interactive=not modules.config.default_black_out_nsfw,
                                                     info='Use black image if NSFW is detected.')

                        black_out_nsfw.change(lambda x: gr.update(value=x, interactive=not x),
                                              inputs=black_out_nsfw, outputs=disable_preview, queue=False,
                                              show_progress=False)

                        if not args_manager.args.disable_image_log:
                            save_final_enhanced_image_only = gr.Checkbox(label='Save only final enhanced image',
                                                                         value=modules.config.default_save_only_final_enhanced_image)

                        if not args_manager.args.disable_metadata:
                            save_metadata_to_images = gr.Checkbox(label='Save Metadata to Images', value=modules.config.default_save_metadata_to_images,
                                                                  info='Adds parameters to generated images allowing manual regeneration.')
                            metadata_scheme = gr.Radio(label='Metadata Scheme', choices=flags.metadata_scheme, value=modules.config.default_metadata_scheme,
                                                       info='Image Prompt parameters are not included. Use png and a1111 for compatibility with Civitai.',
                                                       visible=modules.config.default_save_metadata_to_images)

                            save_metadata_to_images.change(lambda x: gr.update(visible=x), inputs=[save_metadata_to_images], outputs=[metadata_scheme],
                                                           queue=False, show_progress=False)

                    with gr.Tab(label='Control'):
                        debugging_cn_preprocessor = gr.Checkbox(label='Debug Preprocessors', value=False,
                                                                info='See the results from preprocessors.')
                        skipping_cn_preprocessor = gr.Checkbox(label='Skip Preprocessors', value=False,
                                                               info='Do not preprocess images. (Inputs are already canny/depth/cropped-face/etc.)')

                        mixing_image_prompt_and_vary_upscale = gr.Checkbox(label='Mixing Image Prompt and Vary/Upscale',
                                                                           value=False)
                        mixing_image_prompt_and_inpaint = gr.Checkbox(label='Mixing Image Prompt and Inpaint',
                                                                      value=False)

                        controlnet_softness = gr.Slider(label='Softness of ControlNet', minimum=0.0, maximum=1.0,
                                                        step=0.001, value=0.25,
                                                        info='Similar to the Control Mode in A1111 (use 0.0 to disable). ')

                        with gr.Tab(label='Canny'):
                            canny_low_threshold = gr.Slider(label='Canny Low Threshold', minimum=1, maximum=255,
                                                            step=1, value=64)
                            canny_high_threshold = gr.Slider(label='Canny High Threshold', minimum=1, maximum=255,
                                                             step=1, value=128)

                    with gr.Tab(label='Inpaint'):
                        debugging_inpaint_preprocessor = gr.Checkbox(label='Debug Inpaint Preprocessing', value=False)
                        debugging_enhance_masks_checkbox = gr.Checkbox(label='Debug Enhance Masks', value=False,
                                                                       info='Show enhance masks in preview and final results')
                        debugging_dino = gr.Checkbox(label='Debug GroundingDINO', value=False,
                                                     info='Use GroundingDINO boxes instead of more detailed SAM masks')
                        inpaint_disable_initial_latent = gr.Checkbox(label='Disable initial latent in inpaint', value=False)
                        inpaint_engine = gr.Dropdown(label='Inpaint Engine',
                                                     value=modules.config.default_inpaint_engine_version,
                                                     choices=flags.inpaint_engine_versions,
                                                     info='Version of Fooocus inpaint model. If set, use performance Quality or Speed (no performance LoRAs) for best results.')
                        inpaint_strength = gr.Slider(label='Inpaint Denoising Strength',
                                                     minimum=0.0, maximum=1.0, step=0.001, value=1.0,
                                                     info='Same as the denoising strength in A1111 inpaint. '
                                                          'Only used in inpaint, not used in outpaint. '
                                                          '(Outpaint always use 1.0)')
                        inpaint_respective_field = gr.Slider(label='Inpaint Respective Field',
                                                             minimum=0.0, maximum=1.0, step=0.001, value=0.618,
                                                             info='The area to inpaint. '
                                                                  'Value 0 is same as "Only Masked" in A1111. '
                                                                  'Value 1 is same as "Whole Image" in A1111. '
                                                                  'Only used in inpaint, not used in outpaint. '
                                                                  '(Outpaint always use 1.0)')
                        inpaint_erode_or_dilate = gr.Slider(label='Mask Erode or Dilate',
                                                            minimum=-64, maximum=64, step=1, value=0,
                                                            info='Positive value will make white area in the mask larger, '
                                                                 'negative value will make white area smaller. '
                                                                 '(default is 0, always processed before any mask invert)')
                        dino_erode_or_dilate = gr.Slider(label='GroundingDINO Box Erode or Dilate',
                                                         minimum=-64, maximum=64, step=1, value=0,
                                                         info='Positive value will make white area in the mask larger, '
                                                              'negative value will make white area smaller. '
                                                              '(default is 0, processed before SAM)')

                        inpaint_mask_color = gr.ColorPicker(label='Inpaint brush color', value='#FFFFFF', elem_id='inpaint_brush_color')

                        inpaint_ctrls = [debugging_inpaint_preprocessor, inpaint_disable_initial_latent, inpaint_engine,
                                         inpaint_strength, inpaint_respective_field,
                                         inpaint_advanced_masking_checkbox, invert_mask_checkbox, inpaint_erode_or_dilate]

                        inpaint_advanced_masking_checkbox.change(lambda x: [gr.update(visible=x)] * 2,
                                                                 inputs=inpaint_advanced_masking_checkbox,
                                                                 outputs=[inpaint_mask_image, inpaint_mask_generation_col],
                                                                 queue=False, show_progress=False)

                        inpaint_mask_color.change(lambda x: gr.update(brush_color=x), inputs=inpaint_mask_color,
                                                  outputs=inpaint_input_image,
                                                  queue=False, show_progress=False)

                    with gr.Tab(label='FreeU'):
                        freeu_enabled = gr.Checkbox(label='Enabled', value=False)
                        freeu_b1 = gr.Slider(label='B1', minimum=0, maximum=2, step=0.01, value=1.01)
                        freeu_b2 = gr.Slider(label='B2', minimum=0, maximum=2, step=0.01, value=1.02)
                        freeu_s1 = gr.Slider(label='S1', minimum=0, maximum=4, step=0.01, value=0.99)
                        freeu_s2 = gr.Slider(label='S2', minimum=0, maximum=4, step=0.01, value=0.95)
                        freeu_ctrls = [freeu_enabled, freeu_b1, freeu_b2, freeu_s1, freeu_s2]

                def dev_mode_checked(r):
                    return gr.update(visible=r)

                dev_mode.change(dev_mode_checked, inputs=[dev_mode], outputs=[dev_tools],
                                queue=False, show_progress=False)

                def refresh_files_clicked():
                    modules.config.update_files()
                    results = [gr.update(choices=modules.config.model_filenames)]
                    results += [gr.update(choices=['None'] + modules.config.model_filenames)]
                    results += [gr.update(choices=[flags.default_vae] + modules.config.vae_filenames)]
                    if not args_manager.args.disable_preset_selection:
                        results += [gr.update(choices=modules.config.available_presets)]
                    for i in range(modules.config.default_max_lora_number):
                        results += [gr.update(interactive=True),
                                    gr.update(choices=['None'] + modules.config.lora_filenames), gr.update()]
                    return results

                refresh_files_output = [base_model, refiner_model, vae_name]
                if not args_manager.args.disable_preset_selection:
                    refresh_files_output += [preset_selection]
                refresh_files.click(refresh_files_clicked, [], refresh_files_output + lora_ctrls,
                                    queue=False, show_progress=False)

        with studio_panel:
            with gr.Row(elem_id='generate_bar'):
                generate_button = gr.Button(label="Generate", value="Generate", elem_classes='type_row', elem_id='generate_button', visible=True)
                reset_button = gr.Button(label="Reconnect", value="Reconnect", elem_classes='type_row', elem_id='reset_button', visible=False)
                load_parameter_button = gr.Button(label="Load Parameters", value="Load Parameters", elem_classes='type_row', elem_id='load_parameter_button', visible=False)
                skip_button = gr.Button(label="Skip", value="Skip", elem_classes='type_row_half', elem_id='skip_button', visible=False)
                stop_button = gr.Button(label="Stop", value="Stop", elem_classes='type_row_half', elem_id='stop_button', visible=False)

                stop_button.click(runner.stop, queue=False, show_progress=False, _js='cancelGenerateForever')
                skip_button.click(runner.skip, queue=False, show_progress=False)

        with gr.Column(scale=2, elem_id='studio_canvas', elem_classes='canvas'):
            start_view = gr.HTML(studio.start_html('file=sdxl_styles/samples/'), elem_id='start_view')
            with gr.Row():
                progress_window = grh.Image(label='Preview', show_label=True, visible=False, height=768,
                                            elem_classes=['main_view'])
                progress_gallery = gr.Gallery(label='Finished Images', show_label=True, object_fit='contain',
                                              height=768, visible=False, elem_classes=['main_view', 'image_gallery'])
            progress_html = gr.HTML(value=modules.html.make_progress_html(32, 'Progress 32%'), visible=False,
                                    elem_id='progress-bar', elem_classes='progress-bar')
            queue_list = gr.HTML(visible=False, elem_id='queue_list')
            queue_command, run_started = pages.command_box('queue_command'), gr.Textbox(visible=False, elem_id='run_started')
            gallery = gr.Gallery(label='Gallery', show_label=False, object_fit='contain', visible=True, height=768,
                                 elem_classes=['resizable_area', 'main_view', 'final_gallery', 'image_gallery'],
                                 elem_id='final_gallery')
            with gr.Column(elem_id='result_tools'):
                with gr.Row(elem_id='result_actions', elem_classes='tools'):
                    # text, id, action to choose, start right away
                    result_buttons = [(gr.Button(value=text, size='sm', elem_id=elem_id), action, start) for text, elem_id, action, start in [
                        ('Upscale', 'result_upscale', studio.UPSCALE, True), ('More like this', 'result_vary', studio.VARIATIONS, True),
                        ('Fix face and hands', 'result_fix', studio.FIX, True), ('Extend', 'result_extend', studio.EXTEND, True),
                        ('Edit part of it', 'result_edit', studio.EDIT, False), ('Erase something', 'result_erase', studio.ERASE, False),
                        ('New background', 'result_background', studio.BACKGROUND, False), ('Use as input image', 'result_input', None, False)]]
                    result_editor_button = gr.Button(value='Photo editor', size='sm', elem_id='result_editor')
                    result_compare_button = gr.Button(value='Compare before and after', size='sm', elem_id='result_compare')
                    result_favourite_button = gr.Button(value='Favourite', size='sm', elem_id='result_favourite')
                    result_look_button = gr.Button(value='Save as my look', size='sm', elem_id='result_look')
                    result_tiled_button = gr.Button(value='See it repeated', size='sm', elem_id='result_tiled')
                    result_follow_button = gr.Button(value='Continue from this', size='sm', elem_id='result_follow')
                    result_project_button = gr.Button(value='Add to project', size='sm', elem_id='result_project')
                with gr.Row(visible=False, elem_classes='tools', elem_id='look_form') as look_form:
                    look_name = gr.Textbox(label='Name of your look', show_label=False, container=False, placeholder='Name of your look', lines=1, max_lines=1, elem_id='look_name')
                    look_save_button = gr.Button(value='Save look', size='sm', elem_id='look_save')
                result_files = gr.File(label='Ready to download', visible=False, elem_id='result_files')
                result_details = gr.Textbox(label='Click an image to choose it for these buttons', lines=2, interactive=False, elem_id='result_details')
            compare_view = gr.HTML(visible=False, elem_id='compare_view')

        with workspace, gr.Tab(label='Projects', id='projects') as projects_tab:
            on_projects = pages.projects_page()
        with workspace, gr.Tab(label='Make', id='make') as make_tab:
            on_make = pages.make_page()
        with workspace, gr.Tab(label='Photo editor', id='editor'):
            editor = pages.editor_page()

        with workspace, gr.Tab(label='History', id='history') as history_tab:
            with gr.Row(elem_id='history_bar', elem_classes='tools'):
                history_search = gr.Textbox(show_label=False, container=False, label='Search', placeholder='Search prompts, styles or dates', elem_id='history_search')
                history_album = gr.Dropdown(show_label=False, container=False, label='Album', choices=[studio.ALL_PICTURES], value=studio.ALL_PICTURES, elem_id='history_album')
                history_favourites = gr.Checkbox(label='Favourites only', value=False, container=False, elem_id='history_favourites')
                history_newer_button = gr.Button(value='Newer', size='sm', elem_id='history_newer')
                history_position = gr.Markdown('', elem_id='history_position')
                history_older_button = gr.Button(value='Older', size='sm', elem_id='history_older')
                gr.HTML('<button type="button" id="history_select" class="tool" aria-pressed="false" onclick="history_selecting()">Select</button>', elem_id='history_select_box')
                history_zip_button = gr.Button(value='Download all as ZIP', size='sm', elem_id='history_zip')
                history_sheet_button = gr.Button(value='Make contact sheet', size='sm', elem_id='history_sheet')
            with gr.Row(elem_id='history_bulk', elem_classes='tools'):
                gr.HTML('<span id="marked_count" aria-live="polite">Click the pictures you want</span>', elem_id='marked_box')
                album_name = gr.Dropdown(show_label=False, container=False, label='Album', choices=[], value=None, allow_custom_value=True, elem_id='album_name')
                album_add_button = gr.Button(value='Add to album', size='sm', elem_id='album_add')
                album_remove_button = gr.Button(value='Take out of this album', size='sm', visible=False, elem_id='album_remove')
                marked_zip_button = gr.Button(value='Download', size='sm', elem_id='marked_zip')
                marked_favourite_button = gr.Button(value='Favourite', size='sm', elem_id='marked_favourite')
                marked_delete_button = gr.Button(value='Delete', size='sm', elem_id='marked_delete')
                history_marked = gr.Textbox(visible=False, elem_id='history_marked')
            history_file = gr.File(label='Ready to download', visible=False, elem_id='history_file')
            with gr.Row(elem_id='history_row'):
                history_nothing = gr.HTML(visible=False, elem_id='history_nothing')
                history_gallery = gr.Gallery(label='History', show_label=False, object_fit='cover', columns=6,
                                             height='auto', allow_preview=False, elem_id='history_gallery')
                with gr.Column(elem_id='history_side'):
                    history_picture = gr.HTML(studio.HISTORY_EMPTY, elem_id='history_picture')
                    with gr.Column(visible=False) as history_tools:
                        history_details = gr.Textbox(label='How it was made', lines=5, interactive=False, show_copy_button=True, elem_id='history_details')
                        history_note = gr.Textbox(label='Note', lines=2, placeholder='Your own words, you can search for them', elem_id='history_note')
                        with gr.Row(elem_classes='tools'):
                            history_reuse_button = gr.Button(value='Reuse settings', size='sm', elem_id='history_reuse')
                            history_input_button = gr.Button(value='Use as input image', size='sm', elem_id='history_input')
                            history_editor_button = gr.Button(value='Photo editor', size='sm', elem_id='history_editor')
                            history_favourite_button = gr.Button(value='Favourite', size='sm', elem_id='history_favourite')
                            history_delete_button = gr.Button(value='Delete', size='sm', elem_id='history_delete')
                    history_undo_button = gr.Button(value='Undo delete', size='sm', visible=False, elem_id='history_undo')

        state_is_generating = gr.State(False)
        results_state = gr.State([])
        source_state = gr.State({})  # result -> the image it was made from
        selected_state = gr.State(0)

        load_data_outputs = [advanced_checkbox, image_number, prompt, negative_prompt, style_selections,
                             performance_selection, overwrite_step, overwrite_switch, aspect_ratios_selection,
                             overwrite_width, overwrite_height, guidance_scale, sharpness, adm_scaler_positive,
                             adm_scaler_negative, adm_scaler_end, refiner_swap_method, adaptive_cfg, clip_skip,
                             base_model, refiner_model, refiner_switch, sampler_name, scheduler_name, vae_name,
                             seed_random, image_seed, inpaint_engine, inpaint_engine_state,
                             inpaint_mode] + enhance_inpaint_mode_ctrls + [generate_button,
                             load_parameter_button] + freeu_ctrls + lora_ctrls

        if not args_manager.args.disable_preset_selection:
            def preset_selection_change(preset, is_generating, inpaint_mode):
                preset_content = modules.config.try_get_preset_content(preset) if preset != 'initial' else {}
                preset_prepared = modules.meta_parser.parse_meta_from_preset(preset_content)

                default_model = preset_prepared.get('base_model')
                previous_default_models = preset_prepared.get('previous_default_models', [])
                checkpoint_downloads = preset_prepared.get('checkpoint_downloads', {})
                embeddings_downloads = preset_prepared.get('embeddings_downloads', {})
                lora_downloads = preset_prepared.get('lora_downloads', {})
                vae_downloads = preset_prepared.get('vae_downloads', {})

                preset_prepared['base_model'], preset_prepared['checkpoint_downloads'] = launch.download_models(
                    default_model, previous_default_models, checkpoint_downloads, embeddings_downloads, lora_downloads,
                    vae_downloads)

                if 'prompt' in preset_prepared and preset_prepared.get('prompt') == '':
                    del preset_prepared['prompt']

                return modules.meta_parser.load_parameter_button_click(json.dumps(preset_prepared), is_generating, inpaint_mode)


            def inpaint_engine_state_change(inpaint_engine_version, *args):
                if inpaint_engine_version == 'empty':
                    inpaint_engine_version = modules.config.default_inpaint_engine_version

                result = []
                for inpaint_mode in args:
                    if inpaint_mode != modules.flags.inpaint_option_detail:
                        result.append(gr.update(value=inpaint_engine_version))
                    else:
                        result.append(gr.update())

                return result

            preset_selection.change(preset_selection_change, inputs=[preset_selection, state_is_generating, inpaint_mode], outputs=load_data_outputs, queue=True, show_progress=True) \
                .then(fn=style_sorter.sort_styles, inputs=style_selections, outputs=style_selections, queue=False, show_progress=False) \
                .then(lambda: None, _js='()=>{refresh_style_localization();}') \
                .then(inpaint_engine_state_change, inputs=[inpaint_engine_state] + enhance_inpaint_mode_ctrls, outputs=enhance_inpaint_engine_ctrls, queue=False, show_progress=False)

        performance_selection.change(lambda x: [gr.update(interactive=not flags.Performance.has_restricted_features(x))] * 11 +
                                               [gr.update(visible=not flags.Performance.has_restricted_features(x))] * 1 +
                                               [gr.update(value=flags.Performance.has_restricted_features(x))] * 1,
                                     inputs=performance_selection,
                                     outputs=[
                                         guidance_scale, sharpness, adm_scaler_end, adm_scaler_positive,
                                         adm_scaler_negative, refiner_switch, refiner_model, sampler_name,
                                         scheduler_name, adaptive_cfg, refiner_swap_method, negative_prompt, disable_intermediate_results
                                     ], queue=False, show_progress=False)

        output_format.input(lambda x: gr.update(output_format=x), inputs=output_format)

        advanced_checkbox.change(lambda x: gr.update(visible=x), advanced_checkbox, advanced_column,
                                 queue=False, show_progress=False) \
            .then(fn=lambda: None, _js='refresh_grid_delayed', queue=False, show_progress=False)

        inpaint_mode.change(inpaint_mode_change, inputs=[inpaint_mode, inpaint_engine_state], outputs=[
            inpaint_additional_prompt, outpaint_selections, example_inpaint_prompts,
            inpaint_disable_initial_latent, inpaint_engine,
            inpaint_strength, inpaint_respective_field
        ], show_progress=False, queue=False)

        # load configured default_inpaint_method
        default_inpaint_ctrls = [inpaint_mode, inpaint_disable_initial_latent, inpaint_engine, inpaint_strength, inpaint_respective_field]
        for mode, disable_initial_latent, engine, strength, respective_field in [default_inpaint_ctrls] + enhance_inpaint_update_ctrls:
            shared.gradio_root.load(inpaint_mode_change, inputs=[mode, inpaint_engine_state], outputs=[
                inpaint_additional_prompt, outpaint_selections, example_inpaint_prompts, disable_initial_latent,
                engine, strength, respective_field
            ], show_progress=False, queue=False)

        generate_mask_button.click(fn=when_free(generate_mask),
                                   inputs=[inpaint_input_image, inpaint_mask_model, inpaint_mask_cloth_category,
                                           inpaint_mask_dino_prompt_text, inpaint_mask_sam_model,
                                           inpaint_mask_box_threshold, inpaint_mask_text_threshold,
                                           inpaint_mask_sam_max_detections, dino_erode_or_dilate, debugging_dino],
                                   outputs=inpaint_mask_image, show_progress=True, queue=True)

        ctrls = [generate_image_grid]
        ctrls += [
            prompt, negative_prompt, style_selections,
            performance_selection, aspect_ratios_selection, image_number, output_format, image_seed,
            read_wildcards_in_order, sharpness, guidance_scale
        ]

        ctrls += [base_model, refiner_model, refiner_switch] + lora_ctrls
        ctrls += [input_image_checkbox, current_tab]
        ctrls += [uov_method, uov_input_image]
        ctrls += [outpaint_selections, inpaint_input_image, inpaint_additional_prompt, inpaint_mask_image]
        ctrls += [disable_preview, disable_intermediate_results, disable_seed_increment, black_out_nsfw]
        ctrls += [adm_scaler_positive, adm_scaler_negative, adm_scaler_end, adaptive_cfg, clip_skip]
        ctrls += [sampler_name, scheduler_name, vae_name]
        ctrls += [overwrite_step, overwrite_switch, overwrite_width, overwrite_height, overwrite_vary_strength]
        ctrls += [overwrite_upscale_strength, mixing_image_prompt_and_vary_upscale, mixing_image_prompt_and_inpaint]
        ctrls += [debugging_cn_preprocessor, skipping_cn_preprocessor, canny_low_threshold, canny_high_threshold]
        ctrls += [refiner_swap_method, controlnet_softness]
        ctrls += freeu_ctrls
        ctrls += inpaint_ctrls

        if not args_manager.args.disable_image_log:
            ctrls += [save_final_enhanced_image_only]

        if not args_manager.args.disable_metadata:
            ctrls += [save_metadata_to_images, metadata_scheme]

        ctrls += ip_ctrls
        ctrls += [debugging_dino, dino_erode_or_dilate, debugging_enhance_masks_checkbox,
                  enhance_input_image, enhance_checkbox, enhance_uov_method, enhance_uov_processing_order,
                  enhance_uov_prompt_type]
        ctrls += enhance_ctrls

        studio_ctrls = dict(prompt=prompt, image_number=image_number, input_image_checkbox=input_image_checkbox, current_tab=current_tab,
                            uov_method=uov_method, uov_input_image=uov_input_image,
                            outpaint_selections=outpaint_selections, inpaint_input_image=inpaint_input_image,
                            inpaint_additional_prompt=inpaint_additional_prompt, inpaint_mask_image=inpaint_mask_image,
                            mixing_image_prompt_and_vary_upscale=mixing_image_prompt_and_vary_upscale,
                            mixing_image_prompt_and_inpaint=mixing_image_prompt_and_inpaint,
                            inpaint_disable_initial_latent=inpaint_disable_initial_latent,
                            inpaint_engine=inpaint_engine, inpaint_strength=inpaint_strength,
                            inpaint_respective_field=inpaint_respective_field,
                            inpaint_advanced_masking_checkbox=inpaint_advanced_masking_checkbox,
                            invert_mask_checkbox=invert_mask_checkbox, inpaint_erode_or_dilate=inpaint_erode_or_dilate,
                            style_selections=style_selections, enhance_input_image=enhance_input_image,
                            negative_prompt=negative_prompt, performance_selection=performance_selection, aspect_ratios_selection=aspect_ratios_selection,
                            image_seed=image_seed, sharpness=sharpness, guidance_scale=guidance_scale, base_model=base_model, refiner_model=refiner_model,
                            refiner_switch=refiner_switch, sampler_name=sampler_name, scheduler_name=scheduler_name, vae_name=vae_name,
                            overwrite_width=overwrite_width, overwrite_height=overwrite_height,
                            enhance_checkbox=enhance_checkbox, enhance_uov_method=enhance_uov_method)
        for slot, inputs in enumerate(zip(ip_images, ip_stops, ip_weights, ip_types)):
            studio_ctrls |= {name + (f'_{slot}' if slot else ''): x for name, x in zip(('ip_image', 'ip_stop', 'ip_weight', 'ip_type'), inputs)}
        for i, x in enumerate(enhance_ctrls):
            tab, field = divmod(i, len(studio.ENHANCE_FIELDS))
            studio_ctrls[f'enhance_{tab}_{studio.ENHANCE_FIELDS[field]}'] = x
        for i, x in enumerate(lora_ctrls):
            studio_ctrls[f'lora_{("enabled", "model", "weight")[i % 3]}_{i // 3}'] = x
        studio_ctrl_index = {name: next(i for i, c in enumerate(ctrls) if c is ctrl) for name, ctrl in studio_ctrls.items()}  # positions in the worker's arguments

        def parse_meta(raw_prompt_txt, is_generating):
            loaded_json = None
            if is_json(raw_prompt_txt):
                loaded_json = json.loads(raw_prompt_txt)

            if loaded_json is None:
                if is_generating:
                    return gr.update(), gr.update(), gr.update()
                else:
                    return gr.update(), gr.update(visible=True), gr.update(visible=False)

            return json.dumps(loaded_json), gr.update(visible=False), gr.update(visible=True)

        prompt.input(parse_meta, inputs=[prompt, state_is_generating], outputs=[prompt, generate_button, load_parameter_button], queue=False, show_progress=False)

        load_parameter_button.click(modules.meta_parser.load_parameter_button_click, inputs=[prompt, state_is_generating, inpaint_mode], outputs=load_data_outputs, queue=False, show_progress=False)

        def trigger_metadata_import(file, state_is_generating):
            parameters, metadata_scheme = modules.meta_parser.read_info_from_image(file)
            if parameters is None:
                print('Could not find metadata in the image!')
                parsed_parameters = {}
            else:
                metadata_parser = modules.meta_parser.get_metadata_parser(metadata_scheme)
                parsed_parameters = metadata_parser.to_json(parameters)

            return modules.meta_parser.load_parameter_button_click(parsed_parameters, state_is_generating, inpaint_mode)

        metadata_import_button.click(trigger_metadata_import, inputs=[metadata_input_image, state_is_generating], outputs=load_data_outputs, queue=False, show_progress=True) \
            .then(style_sorter.sort_styles, inputs=style_selections, outputs=style_selections, queue=False, show_progress=False)

        def result_info(results, selected):
            if selected >= len(results):
                return ''
            settings = studio.saved_settings(results[selected])
            return studio.describe_settings(settings) if settings else 'Put together here, not drawn by the model'

        project_id, to_create = on_create.project_id, gr.Tabs.update(selected='create')

        def current_project(chosen):
            return projects.load(OUTPUTS, chosen) if chosen else None

        def start_run(jobs, labels, title, project, source=None, finish=None, expand=True, **more):
            """Puts the jobs in the queue. Returns the values for run_started and note."""
            tasks = studio_run.make_tasks(worker.AsyncTask, studio_ctrl_index, jobs, labels, OUTPUTS, project if expand else None, **more)
            last_step = finish and (lambda results: finish(tasks, results))
            started = runner.add(Batch(title[:90], tasks, source, studio_run.finish_in_project(OUTPUTS, project, last_step)))
            return str(runner.number), gr.update() if started else studio.note_html('Added to the queue')

        @pages.show_errors
        def generate(*args):
            args, (chosen, follow, pattern, random_seed, action, option, image, files, queue_text, looks) = list(args[:len(ctrls)]), args[len(ctrls):]
            index, prompts = studio_ctrl_index, studio.parse_prompt_queue(queue_text)
            images, failed = studio.load_images([file.name for file in files or []])
            if failed:
                gr.Warning(f'Could not read: {", ".join(failed)}')
            project, raw = current_project(chosen), args[index['prompt']]
            if project is None and re.search(r'(?<!\w)@\w', ' '.join(prompts or [raw])):
                gr.Warning('@Names only work inside a project. Choose one above the prompt.')
            args[index['image_seed']] = seed = refresh_seed(random_seed, args[index['image_seed']])
            jobs = studio.build_jobs(args, index, action, option, image, images, prompts, looks)
            has_image = image is not None or bool(images)
            title = ': '.join(filter(None, [action if has_image else None, prompts[0] if prompts else raw])) or 'Without a prompt'
            result = start_run(jobs, [studio.job_label(job, index, prompts or [raw], looks) for job in jobs], title, project, image if not images else None,
                           action=action if has_image else None, follow=follow and project is not None, seamless=pattern)
            if project is not None:
                projects.change(OUTPUTS, project['id'], lambda p: p.update(settings=studio.settings_from_args(args, index, raw)))
            return *result, seed

        @when_free
        def describe_member(image):
            if image is None:
                raise studio.StudioError('Add a picture first.')
            from extras.interrogate import default_interrogator
            return default_interrogator(image)

        pages.connect_projects(on_projects, on_create, note, workspace, studio_image, editor, describe_member)

        run_outputs = [progress_html, progress_window, progress_gallery, gallery, generate_button, stop_button, skip_button, queue_list,
                       results_state, source_state, selected_state, compare_view, result_details, result_files]

        def watch(token):
            """Shows what the runner does. Many changes in a short time become one, which helps slow connections."""
            seen, preview, shots = None, None, None
            while True:
                state = runner.state()
                if not state.active:
                    break
                if state.version != seen:
                    seen, (number, total), (percentage, text) = state.version, state.position, state.progress
                    waiting = runner.html()
                    yield [gr.update(visible=True, value=modules.html.make_progress_html(percentage, (f'{number}/{total} - ' if total > 1 else '') + text)),
                           gr.update(visible=True) if state.preview is preview else gr.update(visible=True, value=state.preview),
                           gr.update() if state.shots == shots else gr.update(visible=bool(state.shots), value=state.shots),
                           gr.update(visible=False), gr.update(value='Add to queue'), gr.update(visible=True), gr.update(visible=True),
                           gr.update(visible=bool(waiting), value=waiting)] + [gr.update()] * (len(run_outputs) - 8)
                    preview, shots = state.preview, state.shots
                time.sleep(0.05)
            for problem in state.problems:
                gr.Warning(problem)
            shots = [(x, caption) for x, caption in state.shots if not isinstance(x, str) or os.path.exists(x)]
            paths = [x for x, _ in shots if isinstance(x, str)]
            yield [gr.update(visible=False), gr.update(visible=False, value=None), gr.update(visible=False, value=None), gr.update(visible=True, value=shots),
                   gr.update(value='Generate'), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False, value=''),
                   [] if args_manager.args.disable_image_log else paths, state.sources, 0, gr.update(visible=False), result_info(paths, 0),
                   gr.update(visible=bool(state.files), value=state.files or None)]
            if args_manager.args.disable_image_log:  # only the copies for the page are kept
                for path in filter(os.path.exists, paths):
                    os.remove(path)

        def attach():
            """For a page that was opened, or lost its connection, while images were being made."""
            recent = runner.active or runner.done and time.time() - runner.finished_at < KEEP_RESULTS
            return f'{runner.number}:{time.time()}' if recent else gr.update()

        generate_button.click(generate, inputs=ctrls + [project_id, on_create.follow, seamless, seed_random, image_action, image_option, studio_image, batch_files, prompt_queue, compare_looks],
                              outputs=[run_started, note, image_seed], show_progress=False) \
            .then(None, _js='studio_taken', queue=False)  # without a function, a call to the server could itself be on its way and be dropped
        run_started.change(watch, inputs=run_started, outputs=run_outputs, show_progress=False) \
            .then(**on_projects.refresh) \
            .then(fn=update_history_link, outputs=history_link, queue=False) \
            .then(fn=lambda: None, _js='studio_finished')
        queue_command.change(lambda command: runner.change(pages.said(command)), inputs=queue_command, queue=False, show_progress=False)
        shared.gradio_root.load(attach, outputs=run_started, queue=False, show_progress=False)
        reset_button.click(lambda: f'{runner.number}:{time.time()}', outputs=run_started, queue=False, show_progress=False) \
            .success(lambda: None, _js='studio_reconnected', queue=False)

        # Studio: projects and makers
        def load_settings(settings):
            """Like Fooocus' own loader, but the settings panel and the number of images stay as they are."""
            loaded = modules.meta_parser.load_parameter_button_click(settings, False, inpaint_mode.value) if settings else [gr.update()] * len(load_data_outputs)
            return [gr.update()] + ([] if settings.get('image_number') else [gr.update()]) + loaded[1 if settings.get('image_number') else 2:]

        sort_styles = dict(fn=style_sorter.sort_styles, inputs=style_selections, outputs=style_selections, queue=False, show_progress=False)

        projects_tab.select(**on_projects.refresh)
        shared.gradio_root.load(lambda: on_projects.show(studio.read_library(OUTPUTS)['project']), outputs=on_projects.everything, queue=False, show_progress=False)
        on_projects.resume.click(pages.show_errors(lambda chosen: load_settings(projects.load(OUTPUTS, chosen)['settings']) + [to_create]), inputs=project_id,
                                 outputs=load_data_outputs + [workspace], queue=False, show_progress=False).then(**sort_styles)

        def maker(function):
            """A button that makes pictures from its own form, with the other settings of the Create page."""
            @pages.show_errors
            def wrapped(*values):
                args, (chosen, random_seed, *form) = list(values[:len(ctrls)]), values[len(ctrls):]
                project = current_project(chosen)
                args[studio_ctrl_index['image_seed']] = refresh_seed(random_seed, args[studio_ctrl_index['image_seed']])
                runs, title, options = function(project, *form)
                plain = {'input_image_checkbox': False, 'overwrite_width': -1, 'overwrite_height': -1}
                own = args[studio_ctrl_index['negative_prompt']]  # what you never want stays, a maker only adds to it
                avoid = lambda changes: {'negative_prompt': ', '.join(filter(None, [own, changes['negative_prompt']]))} if 'negative_prompt' in changes else {}
                jobs = [studio.with_values(args, studio_ctrl_index, plain | changes | avoid(changes)) for _, changes in runs]
                return *start_run(jobs, [label for label, _ in runs], title, project, **options), to_create
            return wrapped

        def design_runs(project, name, subject, headline, line, extra, count):
            design = makers.design_layers(name, headline, line, extra)
            return [(None, makers.design_run(name, subject, count))], f'{name}: {headline or subject}', \
                {'finish': lambda tasks, results: studio_run.finish_designs(OUTPUTS, name, design, results)}

        def product_runs(project, image, cut, about, scenes, own, shape, size, lower, count):
            if image is None:
                raise studio.StudioError('Add a photo of your product first.')
            picture, mask = makers.place_product(cut if cut is not None else studio.cut_out(image), shape, size, lower)
            return makers.product_runs(picture, mask, shape, about, scenes, own, count), f'Product photos: {about or "your product"}', {'action': studio.BACKGROUND}

        def story_runs(project, headline, text, layout, story_look, follow, again):
            if project is None and re.search(r'(?<!\w)@\w', text or ''):
                raise studio.StudioError('@Names only work inside a project. Choose or create one first.')
            scenes, kept, drawn = studio_run.story_plan(OUTPUTS, project, text, story_look, again)
            runs = [(f'Scene {i}', {'prompt': scene, 'image_number': 1, 'style_selections': studio.look_styles(story_look),
                                    'aspect_ratios_selection': modules.config.add_ratio(studio.SIZE_PRESETS[projects.LAYOUTS[layout]])})
                    for i, scene in ((1 + [x for x, _ in scenes].index(scene), scene) for scene in drawn)]
            finish = functools.partial(studio_run.finish_story, OUTPUTS, project, headline, text, story_look, layout, scenes, kept, drawn)
            return runs, f'Story: {headline or scenes[0][0]}', {'follow': follow, 'follow_project': False, 'before': studio_run.scene_before(scenes, kept, drawn), 'finish': finish}

        def setting_runs(project, text, across, across_values, down, down_values):
            runs, columns, rows = makers.test_runs(text, across, across_values, down, down_values)
            return runs, f'Settings test: {text}', {'finish': functools.partial(studio_run.finish_test, columns, rows)}

        def member_runs(project, member_id, kind, name, about, image, always):
            if not (about or '').strip():
                raise studio.StudioError('Describe how it looks first.')
            member_id = projects.save_member(OUTPUTS, project['id'], member_id or None, kind, name, about, image, always, studio.cut_out)

            def finish(tasks, results):
                entry = projects.member(projects.load(OUTPUTS, project['id']), member_id)
                path = next((path for _, paths in results for path in paths), None)
                if path and entry and not entry['picture']:  # the first one becomes the picture that everything else follows
                    projects.save_member(OUTPUTS, project['id'], member_id, entry['kind'], entry['name'], entry['about'], studio.load_image(path), entry['always'], studio.cut_out)
                return []

            return [(name, {'prompt': f'{about.strip()}, {projects.PORTRAITS[kind]}', 'image_number': 2})], f'Draw {name}', {'finish': finish, 'expand': False}

        form = on_projects
        for button, function, inputs in (
            (on_make.design_go, design_runs, [on_make.template, on_make.subject, on_make.title, on_make.line, on_make.extra, on_make.design_count]),
            (on_make.product_go, product_runs, [on_make.product_image, on_make.product_cut, on_make.product_about, on_make.scenes, on_make.own_scenes,
                                                on_make.product_shape, on_make.product_size, on_make.product_lower, on_make.product_count]),
            (on_make.story_go, story_runs, [on_make.story_title, on_make.story_text, on_make.story_layout, on_make.story_look, on_make.story_follow, on_make.story_again]),
            (on_make.test_go, setting_runs, [on_make.test_prompt, on_make.across, on_make.across_values, on_make.down, on_make.down_values]),
            (form.member_draw, member_runs, [form.member_id, form.kind, form.member_name, form.about, form.member_image, form.always])
        ):
            button.click(maker(function), inputs=ctrls + [project_id, seed_random] + inputs, outputs=[run_started, note, workspace], show_progress=False) \
                .success(**on_projects.refresh)
        make_tab.select(pages.first_view, inputs=[on_make.cards, on_make.template, on_make.title, on_make.line, on_make.extra], outputs=[on_make.cards, on_make.preview],
                        queue=False, show_progress=False)

        # Studio: input image and actions
        def paint_area(action, image):
            if action in studio.PAINT_ACTIONS and image is not None:
                return True, gr.Tabs.update(selected='inpaint_tab'), 'inpaint'
            return False, gr.update(), gr.update()

        def image_changed(image, action, files):
            return gr.update(visible=image is not None or bool(files)), *paint_area(action, image)

        def action_changed(action, image, option):
            choices = studio.option_choices(action)
            option = option if option in choices else next(iter(choices), None)
            return gr.update(choices=choices, value=option, visible=len(choices) > 0), \
                studio.HINTS[action], *paint_area(action, image)

        def load_paint_area(action, image):
            return image if action in studio.PAINT_ACTIONS and image is not None else gr.update()

        image_events = [
            studio_image.change(image_changed, inputs=[studio_image, image_action, batch_files],
                                outputs=[studio_actions, input_image_checkbox, image_input_tabs, current_tab],
                                queue=False, show_progress=False),
            image_action.change(action_changed, inputs=[image_action, studio_image, image_option],
                                outputs=[image_option, image_hint, input_image_checkbox, image_input_tabs, current_tab],
                                queue=False, show_progress=False)
        ]
        for event in image_events:
            # Gradio ignores painting on an image that was loaded while the canvas was hidden, so the script waits
            event.then(load_paint_area, inputs=[image_action, studio_image], outputs=inpaint_input_image,
                       queue=False, show_progress=False, _js='wait_for_paint_area')
        batch_files.change(lambda files, image: gr.update(visible=bool(files) or image is not None),
                           inputs=[batch_files, studio_image], outputs=studio_actions, queue=False, show_progress=False)

        def use_sketch(drawing):
            if drawing is None:
                raise gr.Error('Draw something first.')
            return drawing, studio.REFERENCE, gr.update(choices=studio.option_choices(studio.REFERENCE), value='Outlines')

        sketch_button.click(use_sketch, inputs=sketch, outputs=[studio_image, image_action, image_option], queue=False, show_progress=False)

        # Studio: looks, shapes and prompt tools
        look.input(studio.look_styles, inputs=look, outputs=style_selections, queue=False, show_progress=False) \
            .then(style_sorter.sort_styles, inputs=style_selections, outputs=style_selections, queue=False, show_progress=False)
        style_selections.change(studio.look_name, inputs=style_selections, outputs=look, queue=False, show_progress=False)
        size_preset.input(lambda name: modules.config.add_ratio(studio.SIZE_PRESETS[name]), inputs=size_preset,
                          outputs=aspect_ratios_selection, queue=False, show_progress=False)
        aspect_ratios_selection.change(studio.size_name, inputs=aspect_ratios_selection, outputs=size_preset, queue=False, show_progress=False)
        for group in builder_groups:
            group.input(studio.build_prompt, inputs=[prompt] + builder_groups, outputs=prompt, queue=False, show_progress=False)
        avoid_group.input(studio.build_negative_prompt, inputs=[negative_prompt, avoid_group], outputs=negative_prompt, queue=False, show_progress=False)
        surprise_button.click(studio.surprise_prompt, outputs=prompt, queue=False, show_progress=False)

        show_errors = pages.show_errors

        def save_prompt_clicked(text):
            prompts = studio.save_prompt(OUTPUTS, text)
            return gr.update(choices=prompts, value=None), studio.note_html('Prompt saved')

        shared.gradio_root.load(lambda: gr.update(choices=studio.read_library(OUTPUTS)['prompts']),
                                outputs=saved_prompts, queue=False, show_progress=False)
        save_prompt_button.click(show_errors(save_prompt_clicked), inputs=prompt, outputs=[saved_prompts, note], queue=False, show_progress=False)
        saved_prompts.input(lambda text: text or gr.update(), inputs=saved_prompts, outputs=prompt, queue=False, show_progress=False)
        delete_prompt_button.click(show_errors(lambda text: gr.update(choices=studio.delete_prompt(OUTPUTS, text), value=None)),
                                   inputs=saved_prompts, outputs=saved_prompts, queue=False, show_progress=False)

        improve_button.click(refresh_seed, inputs=[seed_random, image_seed], outputs=image_seed, queue=False, show_progress=False) \
            .then(show_errors(when_free(lambda text, seed: studio.improve_prompt(text, int(seed)))), inputs=[prompt, image_seed], outputs=prompt)

        def translate_clicked(text, chosen, progress=gr.Progress()):
            english = translate.to_english(text, chosen, progress)
            studio.change_library(OUTPUTS, lambda library: library.update(language=chosen))
            return english

        translate_button.click(show_errors(translate_clicked), inputs=[foreign, language], outputs=prompt)
        shared.gradio_root.load(lambda: studio.read_library(OUTPUTS)['language'] or None, outputs=language, queue=False, show_progress=False)
        show_mix = dict(fn=studio.mix_html, inputs=prompt, outputs=mix_view, queue=False, show_progress=False)
        prompt.blur(**show_mix)
        for event in (choices_button.click, choices.submit):
            event(show_errors(lambda text, words: (studio.add_choices(text, words), '')), inputs=[prompt, choices], outputs=[prompt, choices], queue=False, show_progress=False).success(**show_mix)

        # Studio: models
        def model_picked(card):
            if card.startswith(studio.OWN_MODEL):
                return gr.update(), card.removeprefix(studio.OWN_MODEL)
            return studio.MODEL_CARDS[card][0], gr.update()

        def earlier_choices():
            missing = [x['link'] for x in studio.read_library(OUTPUTS)['models'] if x['file'] not in modules.config.model_filenames + modules.config.lora_filenames]
            return gr.update(choices=missing, value=None, visible=bool(missing))

        def add_model(link, key, progress=gr.Progress(), *loras):  # Gradio puts the progress at its position in this list
            found = model_links.look_up(link, key)
            name = model_links.install(found, modules.config.paths_checkpoints[0], modules.config.paths_loras[0], progress)
            modules.config.update_files()
            entry = {'link': found['link'], 'file': name, 'kind': found['kind']}
            studio.change_library(OUTPUTS, lambda library: library.update(models=[entry] + [x for x in library['models'] if x['file'] != name]))
            slots, status = [gr.update(choices=['None'] + modules.config.lora_filenames) for _ in loras], f'{name} is ready and chosen'
            if found['kind'] == model_links.LORA and name not in loras:
                free = next((i for i, x in enumerate(loras) if x == 'None'), None)
                if free is None:
                    status = f'{name} is ready. All LoRA places are taken, choose it under Settings, Models'
                else:
                    slots[free] = gr.update(choices=['None'] + modules.config.lora_filenames, value=name)
                    status += f' as LoRA {free + 1}, under Settings, Models'
            chosen = {'value': name} if found['kind'] == model_links.CHECKPOINT else {}
            return [gr.update(choices=modules.config.model_filenames, **chosen), gr.update(choices=['None'] + modules.config.model_filenames),
                    gr.update(choices=studio.model_choices()), earlier_choices(), f'<p class="quiet_text">{html.escape(status)}</p>', ''] + slots

        lora_models = lora_ctrls[1::3]
        if args_manager.args.disable_preset_selection:
            model_card.input(lambda card: model_picked(card)[1], inputs=model_card, outputs=base_model, queue=False, show_progress=False)
        else:
            model_card.input(model_picked, inputs=model_card, outputs=[preset_selection, base_model], queue=False, show_progress=False)
        for control in (base_model, performance_selection):
            control.change(studio.model_card, inputs=[base_model, performance_selection], outputs=model_card, queue=False, show_progress=False)
        model_link_button.click(show_errors(add_model), inputs=[model_link, model_key] + lora_models,
                                outputs=[base_model, refiner_model, model_card, earlier_models, model_status, model_link] + lora_models)
        earlier_models.input(lambda link: link, inputs=earlier_models, outputs=model_link, queue=False, show_progress=False)
        shared.gradio_root.load(earlier_choices, outputs=earlier_models, queue=False, show_progress=False)

        # Studio: own looks
        def look_picked(command):
            name = pages.said(command)
            return load_settings(studio.own_look(OUTPUTS, name)['settings']) + [name, studio.own_looks_html(OUTPUTS, name), gr.update(visible=True)]

        def delete_look(name):
            studio.delete_look(OUTPUTS, name)
            return '', studio.own_looks_html(OUTPUTS), gr.update(visible=False), studio.note_html('Look deleted')

        look_pick.change(show_errors(look_picked), inputs=look_pick, outputs=load_data_outputs + [look_chosen, own_looks, look_tools], queue=False, show_progress=False).then(**sort_styles)
        delete_look_button.click(show_errors(delete_look), inputs=look_chosen, outputs=[look_chosen, own_looks, look_tools, note], queue=False, show_progress=False)
        shared.gradio_root.load(lambda: studio.own_looks_html(OUTPUTS), outputs=own_looks, queue=False, show_progress=False)

        # Studio: results
        def image_selected(results, evt: gr.SelectData):
            return evt.index, result_info(results, evt.index)

        def selected_result(results, selected):
            if not results:
                raise gr.Error('Create an image first.')
            path = results[selected] if selected < len(results) else results[0]
            if not os.path.exists(path):
                raise gr.Error('That image file no longer exists.')
            return path

        def use_result(action):
            return lambda results, selected: (studio.load_image(selected_result(results, selected)),
                                              gr.update() if action is None else action)

        def show_comparison(results, selected, source):
            path = selected_result(results, selected)
            if path not in source:
                raise gr.Error('There is no "before" image. Add an input image, then create.')
            return gr.update(visible=True, value=studio.compare_html(source[path], path))

        def show_repeated(results, selected):
            with Image.open(selected_result(results, selected)) as image:
                return gr.update(visible=True, value=studio.image_html(layers.tiled(image.convert('RGB'), 3)))

        def save_look(results, selected, name):
            studio.save_look(OUTPUTS, name, selected_result(results, selected))
            return studio.own_looks_html(OUTPUTS), '', gr.update(visible=False), studio.note_html('Look saved, it is next to the built-in ones')

        def add_to_project(results, selected, chosen):
            if not chosen:
                raise studio.StudioError('Choose a project first, above the prompt.')
            projects.add_pictures(OUTPUTS, chosen, [selected_result(results, selected)])
            return studio.note_html('Added to the project')

        def follow_result(results, selected, chosen):
            path = selected_result(results, selected)
            if not chosen:
                raise studio.StudioError('Choose a project first, above the prompt.')
            projects.add_pictures(OUTPUTS, chosen, [path])
            return on_projects.continue_from(chosen, path)

        @show_errors
        def cut_out_clicked(image, files, chosen):
            images, failed = studio.load_images([file.name for file in files or []])
            if failed:
                gr.Warning(f'Could not read: {", ".join(failed)}')
            images = images or ([image] if image is not None else [])
            if not images:
                raise studio.StudioError('Add an image first.')
            return start_run([], [], 'Remove background', current_project(chosen), image if len(images) == 1 else None,
                         lambda tasks, results: [(studio.save_cut_out(x), 'Without background') for x in images[:studio.MAX_JOBS]])

        gallery.select(image_selected, inputs=results_state, outputs=[selected_state, result_details], queue=False, show_progress=False)
        for button, action, start in result_buttons:
            event = button.click(use_result(action), inputs=[results_state, selected_state],
                                 outputs=[studio_image, image_action], queue=False, show_progress=False)
            if start:  # not reached when there is no result to use
                event.success(lambda: None, _js='studio_generate', queue=False, show_progress=False)
        to_view = "() => { setTimeout(() => document.querySelector('#compare_view .compare, #compare_view .preview')?.scrollIntoView({block: 'center'}), 100); }"
        result_compare_button.click(show_comparison, inputs=[results_state, selected_state, source_state],
                                    outputs=compare_view, queue=False, show_progress=False) \
            .success(lambda: None, _js=to_view, queue=False, show_progress=False)
        result_tiled_button.click(show_repeated, inputs=[results_state, selected_state], outputs=compare_view, queue=False, show_progress=False) \
            .success(lambda: None, _js=to_view, queue=False, show_progress=False)
        result_look_button.click(lambda: gr.update(visible=True), outputs=look_form, queue=False, show_progress=False) \
            .then(lambda: None, _js="() => { setTimeout(() => document.querySelector('#look_name textarea, #look_name input').focus(), 100); }", queue=False)
        for event in (look_save_button.click, look_name.submit):
            event(show_errors(save_look), inputs=[results_state, selected_state, look_name], outputs=[own_looks, look_name, look_form, note], queue=False, show_progress=False)
        result_project_button.click(show_errors(add_to_project), inputs=[results_state, selected_state, project_id], outputs=note, queue=False, show_progress=False) \
            .success(**on_projects.refresh)
        result_follow_button.click(show_errors(follow_result), inputs=[results_state, selected_state, project_id],
                                   outputs=on_projects.refresh['outputs'] + [on_create.follow, workspace, note], queue=False, show_progress=False)

        def favourite(path):
            added = studio.toggle_favourite(OUTPUTS, path)
            return studio.note_html('Added to favourites' if added else 'Removed from favourites')

        result_favourite_button.click(show_errors(lambda results, selected: favourite(selected_result(results, selected))),
                                      inputs=[results_state, selected_state], outputs=note, queue=False, show_progress=False)
        cut_out_button.click(cut_out_clicked, inputs=[studio_image, batch_files, project_id], outputs=[run_started, note], show_progress=False)

        # Studio: photo editor
        pages.connect_editor(editor, note)
        editor.input.click(lambda source, *values: (editor.finished_image(source, *values), to_create), inputs=[editor.source] + editor.inputs,
                           outputs=[studio_image, workspace], queue=False, show_progress=False)
        opened_editor = [editor.image, editor.is_design] + editor.inputs + [workspace]

        def to_editor(path, was_design):
            return pages.open_in_editor(editor, path, was_design) + [gr.Tabs.update(selected='editor')]

        result_editor_button.click(lambda results, selected, was_design: to_editor(selected_result(results, selected), was_design),
                                   inputs=[results_state, selected_state, editor.is_design], outputs=opened_editor, queue=False, show_progress=False)

        # Studio: history
        history_paths = gr.State([])
        history_page_state = gr.State(0)
        history_shown = gr.Textbox(visible=False)  # filters of the visible page, see editor.shown
        history_selected = gr.State(None)
        history_trashed = gr.State([])

        def album_pictures(album):
            """Paths inside the outputs folder, or None for all pictures."""
            if album.startswith(studio.PROJECT_ALBUM):
                project = projects.by_name(OUTPUTS, album.removeprefix(studio.PROJECT_ALBUM))
                return project['pictures'] if project else []
            return None if album == studio.ALL_PICTURES else studio.read_library(OUTPUTS)['albums'].get(album, [])

        def album_choices(chosen):
            albums = list(studio.read_library(OUTPUTS)['albums'])
            names = [studio.ALL_PICTURES] + albums + [studio.PROJECT_ALBUM + x['name'] for x in projects.all_projects(OUTPUTS)]
            return gr.update(choices=names, value=chosen if chosen in names else studio.ALL_PICTURES), gr.update(choices=albums)

        def load_history(page, query, album, favourites_only):
            paths, thumbnails, page, last = studio.history_page(OUTPUTS, page, query, favourites_only, album_pictures(album or studio.ALL_PICTURES))
            numbers, favourites = studio.frame_numbers(OUTPUTS), set(studio.find_outputs(OUTPUTS, '', True))
            captions = [f'{numbers[path]:03d}' + (' · favourite' if path in favourites else '') for path in paths]
            title, text = ('Nothing matches', 'Try other words, another album, or turn off Favourites only') if query or favourites_only or album != studio.ALL_PICTURES \
                else ('No images yet', 'Every picture you make is kept here, with the words and settings it was made with')
            return gr.update(value=list(zip(thumbnails, captions)), visible=bool(paths)), paths, page, f'Page {page + 1} of {last}' if paths else title, \
                repr((query, album, favourites_only)), '', gr.update(visible=not paths, value=f'<div class="empty tall"><h2>{title}</h2><p>{text}</p></div>')

        def reload_outdated(shown, *filters):
            # a slow answer can arrive after a newer one and replace it
            return load_history(0, *filters) if shown != repr(filters) else [gr.update()] * len(history_outputs)

        def existing(path):
            if not path or not os.path.exists(path):
                raise gr.Error('Choose an image first.')
            return path

        def history_clicked(paths, evt: gr.SelectData):
            path = existing(paths[evt.index] if evt.index < len(paths) else None)
            return path, studio.picture_html(path, f'{studio.frame_numbers(OUTPUTS)[path]:03d}'), studio.describe_settings(studio.saved_settings(path)), \
                gr.update(visible=True), studio.read_library(OUTPUTS)['notes'].get(studio._relative(OUTPUTS, path), '')

        def history_reuse(path, mode):
            settings = studio.saved_settings(path) if path else None
            if not settings:
                raise gr.Error('This image has no saved settings.')
            return modules.meta_parser.load_parameter_button_click(settings, False, mode) + [to_create]

        def history_delete(paths):
            trashed = [studio.trash_output(OUTPUTS, existing(path)) for path in paths]
            return trashed, None, studio.HISTORY_EMPTY, gr.update(visible=False), gr.update(visible=True), \
                studio.note_html('Moved to the folder studio/trash in your outputs')

        def history_undo(trashed):
            for path in filter(os.path.exists, trashed):
                studio.restore_output(OUTPUTS, path)
            return [], gr.update(visible=False)

        def marked(paths, marks):
            """The pictures that were clicked in "Select"."""
            chosen = [paths[int(x)] for x in (marks or '').split(',') if x.isdigit() and int(x) < len(paths)]
            if not chosen:
                raise studio.StudioError('Click the pictures you want first.')
            return [existing(path) for path in chosen]

        def album_add(paths, marks, name):
            count = studio.add_to_album(OUTPUTS, name, marked(paths, marks))
            return studio.note_html(f'{" ".join(name.split())} now holds {count} {"picture" if count == 1 else "pictures"}')

        def album_take_out(paths, marks, album):
            if album.startswith(studio.PROJECT_ALBUM):
                raise studio.StudioError('Take pictures out of a project on the Projects page.')
            studio.remove_from_album(OUTPUTS, album, marked(paths, marks))
            return studio.note_html(f'Taken out of {album}')

        def favourite_marked(paths, marks):
            known = {studio._relative(OUTPUTS, path): path for path in marked(paths, marks)}
            new = [path for relative, path in known.items() if relative not in studio.read_library(OUTPUTS)['favourites']]
            for path in new or known.values():  # all of them are favourites already: take them off the list
                studio.toggle_favourite(OUTPUTS, path)
            return studio.note_html('Added to favourites' if new else 'Removed from favourites')

        quiet = dict(queue=False, show_progress=False)
        history_filter = [history_search, history_album, history_favourites]
        history_outputs = [history_gallery, history_paths, history_page_state, history_position, history_shown, history_marked, history_nothing]
        refresh_albums = dict(fn=album_choices, inputs=history_album, outputs=[history_album, album_name], **quiet)
        same_page = dict(fn=load_history, inputs=[history_page_state] + history_filter, outputs=history_outputs, **quiet)
        first_page = dict(fn=lambda *x: load_history(0, *x), inputs=history_filter, outputs=history_outputs, **quiet)
        history_events = [history_tab.select(**refresh_albums).then(**first_page)] + [x.change(**first_page) for x in history_filter]
        history_album.change(lambda album: gr.update(visible=album != studio.ALL_PICTURES and not album.startswith(studio.PROJECT_ALBUM)), inputs=history_album, outputs=album_remove_button, **quiet)
        for button, step in ((history_newer_button, -1), (history_older_button, 1)):
            history_events.append(button.click(lambda page, *x, step=step: load_history(page + step, *x), inputs=[history_page_state] + history_filter,
                                               outputs=history_outputs, **quiet))
        for event in history_events:
            event.then(reload_outdated, inputs=[history_shown] + history_filter, outputs=history_outputs, **quiet)
        history_gallery.select(history_clicked, inputs=history_paths, outputs=[history_selected, history_picture, history_details, history_tools, history_note], **quiet) \
            .success(lambda: None, _js="() => { if (window.innerWidth < 900) document.getElementById('history_side').scrollIntoView(); }", **quiet)
        history_note.blur(show_errors(lambda path, text: studio.save_note(OUTPUTS, existing(path), text)), inputs=[history_selected, history_note], **quiet)
        history_reuse_button.click(history_reuse, inputs=[history_selected, inpaint_mode], outputs=load_data_outputs + [workspace], **quiet).then(**sort_styles)
        history_input_button.click(lambda path: (studio.load_image(existing(path)), to_create), inputs=history_selected, outputs=[studio_image, workspace], **quiet)
        history_editor_button.click(lambda path, was_design: to_editor(existing(path), was_design), inputs=[history_selected, editor.is_design], outputs=opened_editor, **quiet)
        history_favourite_button.click(show_errors(lambda path: favourite(existing(path))), inputs=history_selected, outputs=note, **quiet).then(**same_page)
        after_delete = [history_trashed, history_selected, history_picture, history_tools, history_undo_button, note]
        history_delete_button.click(show_errors(lambda path: history_delete([path])), inputs=history_selected, outputs=after_delete, **quiet).then(**same_page)
        history_undo_button.click(history_undo, inputs=history_trashed, outputs=[history_trashed, history_undo_button], **quiet).then(**same_page)
        for button, make in ((history_zip_button, studio.zip_images), (history_sheet_button, lambda paths: studio.contact_sheet(OUTPUTS, paths))):
            button.click(show_errors(lambda query, album, favourites_only, make=make: gr.update(visible=True, value=make(
                studio.find_outputs(OUTPUTS, query, favourites_only, album_pictures(album))))), inputs=history_filter, outputs=history_file)
        chosen_pictures = [history_paths, history_marked]
        album_add_button.click(show_errors(album_add), inputs=chosen_pictures + [album_name], outputs=note, **quiet).success(**refresh_albums).then(**same_page)
        album_remove_button.click(show_errors(album_take_out), inputs=chosen_pictures + [history_album], outputs=note, **quiet).success(**refresh_albums).then(**same_page)
        marked_zip_button.click(show_errors(lambda paths, marks: gr.update(visible=True, value=studio.zip_images(marked(paths, marks)))), inputs=chosen_pictures, outputs=history_file)
        marked_favourite_button.click(show_errors(favourite_marked), inputs=chosen_pictures, outputs=note, **quiet).success(**same_page)
        marked_delete_button.click(show_errors(lambda paths, marks: history_delete(marked(paths, marks))), inputs=chosen_pictures, outputs=after_delete, **quiet).success(**same_page)

        for notification_file in ['notification.ogg', 'notification.mp3']:
            if os.path.exists(notification_file):
                gr.Audio(interactive=False, value=notification_file, elem_id='audio_notification', visible=False)
                break

        @when_free
        def trigger_describe(modes, img, apply_styles):
            describe_prompts = []
            styles = set()

            if flags.describe_type_photo in modes:
                from extras.interrogate import default_interrogator as default_interrogator_photo
                describe_prompts.append(default_interrogator_photo(img))
                styles.update(["Fooocus V2", "Fooocus Enhance", "Fooocus Sharp"])

            if flags.describe_type_anime in modes:
                from extras.wd14tagger import default_interrogator as default_interrogator_anime
                describe_prompts.append(default_interrogator_anime(img))
                styles.update(["Fooocus V2", "Fooocus Masterpiece"])

            if len(styles) == 0 or not apply_styles:
                styles = gr.update()
            else:
                styles = list(styles)

            if len(describe_prompts) == 0:
                describe_prompt = gr.update()
            else:
                describe_prompt = ', '.join(describe_prompts)

            return describe_prompt, styles

        def describe_quick(modes, img, apply_styles):
            if img is None:
                gr.Warning('Add an image first.')
                return gr.update(), gr.update()
            return trigger_describe(modes, img, apply_styles)

        describe_quick_button.click(describe_quick, inputs=[describe_methods, studio_image, describe_apply_styles],
                                    outputs=[prompt, style_selections], show_progress=True, queue=True) \
            .then(fn=style_sorter.sort_styles, inputs=style_selections, outputs=style_selections, queue=False, show_progress=False) \
            .then(lambda: None, _js='()=>{refresh_style_localization();}')

        describe_btn.click(trigger_describe, inputs=[describe_methods, describe_input_image, describe_apply_styles],
                           outputs=[prompt, style_selections], show_progress=True, queue=True) \
            .then(fn=style_sorter.sort_styles, inputs=style_selections, outputs=style_selections, queue=False, show_progress=False) \
            .then(lambda: None, _js='()=>{refresh_style_localization();}')

        if args_manager.args.enable_auto_describe_image:
            def trigger_auto_describe(mode, img, prompt, apply_styles):
                # keep prompt if not empty
                if prompt == '':
                    return trigger_describe(mode, img, apply_styles)
                return gr.update(), gr.update()

            uov_input_image.upload(trigger_auto_describe, inputs=[describe_methods, uov_input_image, prompt, describe_apply_styles],
                                   outputs=[prompt, style_selections], show_progress=True, queue=True) \
                .then(fn=style_sorter.sort_styles, inputs=style_selections, outputs=style_selections, queue=False, show_progress=False) \
                .then(lambda: None, _js='()=>{refresh_style_localization();}')

            enhance_input_image.upload(lambda: gr.update(value=True), outputs=enhance_checkbox, queue=False, show_progress=False) \
                .then(trigger_auto_describe, inputs=[describe_methods, enhance_input_image, prompt, describe_apply_styles],
                      outputs=[prompt, style_selections], show_progress=True, queue=True) \
                .then(fn=style_sorter.sort_styles, inputs=style_selections, outputs=style_selections, queue=False, show_progress=False) \
                .then(lambda: None, _js='()=>{refresh_style_localization();}')

def dump_default_english_config():
    from modules.localization import dump_english_config
    dump_english_config(grh.all_components)


# dump_default_english_config()

shared.gradio_root.launch(
    inbrowser=args_manager.args.in_browser,
    server_name=args_manager.args.listen,
    server_port=args_manager.args.port,
    share=args_manager.args.share,
    auth=check_auth if (args_manager.args.share or args_manager.args.listen) and auth_enabled else None,
    allowed_paths=[OUTPUTS],
    blocked_paths=[constants.AUTH_FILENAME]
)
