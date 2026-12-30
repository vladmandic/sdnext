import os
import time
import asyncio
import gradio as gr
from modules.control import unit
from modules import errors, shared, progress, generation_parameters_copypaste, call_queue, scripts_manager, masking, images, processing_vae, timer # pylint: disable=ungrouped-imports
from modules import ui_common, ui_sections, ui_guidance
from modules import ui_control_helpers as helpers
from modules.logger import log
from modules.memstats import ram_stats
import installer


gr_height = 512
max_units = shared.opts.control_max_units
units: list[unit.Unit] = [] # main state variable
controls: list[gr.components.Component] = [] # list of gr controls
debug = log.trace if os.environ.get('SD_CONTROL_DEBUG', None) is not None else lambda *args, **kwargs: None
use_generator = os.environ.get('SD_USE_GENERATOR', None) is not None
use_async = os.environ.get('SD_USE_ASYNC', None) is not None


def _chat_import_default(component):
    value = component.value
    if getattr(component, 'multiselect', False) and value is None:
        return []
    try:
        return component.preprocess(component.postprocess(value))
    except Exception as exc:
        log.debug(f'Chat: Control default normalization failed for {component.label}: {exc}')
        return value


def init_chat_send(control_import_fields, input_script_args):
    from modules.chat import api as chat_api
    if not chat_api.is_enabled():
        return
    chat_session_id = gr.Textbox(value='', elem_id='control-chat-session-id', elem_classes='chat-control-capture')
    chat_import_result = gr.JSON(value={}, elem_id='control-chat-import-result', elem_classes='chat-control-capture')
    chat_import_button = gr.Button(value='Import Control settings', elem_id='control-chat-import', elem_classes='chat-control-capture')

    def capture_chat_control_settings(*values):
        session_id = values[-1]
        field_count = len(control_import_fields)
        captured_values = dict(zip([name for name, _component in control_import_fields], values[:field_count]))
        script_values = values[field_count:-1]
        defaults = { name: _chat_import_default(component) for name, component in control_import_fields }
        try:
            from modules.chat import api as chat_api, commands as chat_commands
            captured_extras = chat_commands.capture_control_extras(script_values)
            result = chat_api.import_control_settings(
                session_id,
                captured_values,
                defaults,
                extras=captured_extras,
            )
            result['capture_id'] = time.time_ns()
            return result
        except Exception as exc:
            detail = getattr(exc, 'detail', str(exc) or 'Control settings could not be imported')
            log.error(f'Chat: Control settings import failed: {exc}')
            return {'error': str(detail), 'capture_id': time.time_ns()}

    chat_import_button.click(
        fn=capture_chat_control_settings,
        inputs=[component for _name, component in control_import_fields] + input_script_args + [chat_session_id],
        outputs=[chat_import_result],
        queue=False,
        show_progress='hidden',
    )
    chat_import_result.change(
        fn=None,
        _js="(result) => { window.dispatchEvent(new CustomEvent('sdnext-chat-control-imported', { detail: result })); }",
        inputs=[chat_import_result],
        outputs=[],
        queue=False,
        show_progress='hidden',
    )


def return_stats(t: float | None = None):
    if t is None:
        elapsed_text = '⏱ Idle'
    else:
        elapsed = time.perf_counter() - t
        elapsed_m = int(elapsed // 60)
        elapsed_s = elapsed % 60
        elapsed_text = f"⏱ {elapsed_m}m {elapsed_s:.2f}s |" if elapsed_m > 0 else f"⏱ {elapsed_s:.2f}s |"
    summary = timer.process.summary(total=False).replace('=', ' ')
    gpu = ''
    cpu = ''
    if not shared.mem_mon.disabled:
        mem_mon_read = shared.mem_mon.read()
        ooms = mem_mon_read.pop("oom")
        retries = mem_mon_read.pop("retries")
        vram = {k: v // 1048576 for k, v in mem_mon_read.items()}
        peak_mb = max(vram.get('active_peak', 0), vram.get('reserved_peak', 0), vram.get('used', 0))
        peak_gb = round(100.0 * peak_mb / 1024) / 100.0
        used_perc = round(100.0 * peak_mb / vram.get('total', 0)) if vram.get('total', 0) > 0 else 0
        if peak_mb > 0:
            gpu += f"| 🕮 GPU {peak_gb} GB"
            gpu += f" {used_perc}%" if used_perc > 0 else ''
            gpu += f" | Retries {retries} OOM {ooms}" if retries > 0 or ooms > 0 else ''
    ram = ram_stats()
    if ram['used'] > 0:
        # change emoji/symbol for ram to something better
        cpu += f"| 🗒 RAM {ram['used']} GB"
        cpu += f" {round(100.0 * ram['used'] / ram['total'])}%" if ram['total'] > 0 else ''
    return f"<div class='performance hint' id='control-performance'><p>{elapsed_text} {summary} {gpu} {cpu}</p></div>"


def return_controls(res, t: float | None = None):
    # return preview, image, video, gallery, text
    debug(f'Control received: type={type(res)} {res}')
    if t is None:
        perf = ''
    else:
        perf = return_stats(t)
    if res is None: # no response
        return [None, None, None, '', perf]
    elif isinstance(res, str): # error response
        return [None, None, None, res, perf]
    elif isinstance(res, tuple): # standard response received as tuple via control_run->yield(output_images, process_image, result_txt)
        _preview_image = res[1] # may be None
        output_image = res[0][0] if isinstance(res[0], list) else res[0] # may be image or list of images
        if isinstance(res[0], list):
            output_gallery = res[0] if res[0][0] is not None else []
        else:
            output_gallery = [res[0]] if res[0] is not None else [] # must return list, but can receive single image
        result_txt = res[2] if len(res) > 2 else '' # do we have a message
        output_video = res[3] if len(res) > 3 else None # do we have a video filename
        return [output_image, output_video, output_gallery, result_txt, perf]
    else: # unexpected
        return [None, None, None, f'Control: Unexpected response: {type(res)}', perf]


def get_units(*values):
    update = []
    what = None
    for c, v in zip(controls, values, strict=False):
        if isinstance(c, gr.Label): # unit type indicator
            what = c.value['label']
        c.value = v
        if c.elem_id is not None and c.elem_id.startswith('control_unit'):
            _prefix, i, name = c.elem_id.split('-')
            update.append({ 'type': what, 'index': int(i), 'name': name, 'value': v })
    for u in update:
        for i in range(len(units)):
            if units[i].type == u['type'] and units[i].index == u['index']:
                setattr(units[i], u['name'], u['value'])
                break


def generate_click_generator(job_id: str, state: str, active_tab: str, scheduler: str, *args): # pylint: disable=inconsistent-return-statements
    yield from call_queue.run_generator_on_gpu_thread(generate_click_generator_inner(job_id, state, active_tab, scheduler, *args))


def generate_click_generator_inner(job_id: str, state: str, active_tab: str, scheduler: str, *args): # pylint: disable=inconsistent-return-statements
    from modules.control.run import generate
    if scheduler == 'scheduled':
        for results in generate(state, scheduler, units, helpers.input_source, helpers.input_init, helpers.input_mask, active_tab, True, *args):
            yield return_controls(results)
        return

    while helpers.busy:
        debug(f'Control: tab="{active_tab}" job={job_id} busy')
        time.sleep(0.1)
    debug(f'Control: tab="{active_tab}" job={job_id} scheduled="{scheduler}" args={args}')
    progress.add_task_to_queue(job_id)
    with call_queue.get_lock():
        yield [None, None, None, None, 'Control: starting', '']
        shared.mem_mon.reset()
        jobid = shared.state.begin('Control')
        t = time.perf_counter()
        results = {}
        try:
            progress.start_task(job_id, job_name='Image')
            for results in generate(state, scheduler, units, helpers.input_source, helpers.input_init, helpers.input_mask, active_tab, True, *args):
                progress.record_results(job_id, results)
                yield return_controls(results, t)
        except GeneratorExit:
            log.error("Control: generator exit")
            return return_controls(results, t)
        except Exception as e:
            log.error(f"Control exception: {e}")
            errors.display(e, 'Control')
            yield [None, None, None, None, f'Control: Exception: {e}', '']
        finally:
            progress.finish_task(job_id)
            shared.state.end(jobid)


def generate_click(job_id: str, state: str, active_tab: str, scheduler: str, *args):
    from modules.control.run import generate
    if scheduler == 'scheduled': # just add to quueue without locking
        results = None
        for result in generate(state, scheduler, units, helpers.input_source, helpers.input_init, helpers.input_mask, active_tab, True, *args):
            results = result
        return return_controls(results)

    while helpers.busy:
        debug(f'Control: tab="{active_tab}" job={job_id} busy')
        time.sleep(0.1)
    debug(f'Control: tab="{active_tab}" job={job_id} scheduled="{scheduler}" args={args}')
    progress.add_task_to_queue(job_id)
    with call_queue.get_lock():
        results = None
        shared.mem_mon.reset()
        jobid = shared.state.begin('Control')
        try:
            progress.start_task(job_id, job_name='Image')
            t = time.perf_counter()
            for results in generate(state, scheduler, units, helpers.input_source, helpers.input_init, helpers.input_mask, active_tab, True, *args):
                progress.record_results(job_id, results)
        except GeneratorExit:
            log.error("Control: generator exit")
        except Exception as e:
            log.error(f"Control exception: {e}")
            errors.display(e, 'Control')
            return [None, None, None, None, f'Control: Exception: {e}', '']
        finally:
            progress.finish_task(job_id)
            shared.state.end(jobid)
        return return_controls(results, t)


async def generate_click_async(job_id: str, state: str, active_tab: str, scheduler: str, *args):
    return await asyncio.to_thread(generate_click, job_id, state, active_tab, scheduler, *args)


def create_ui(_blocks: gr.Blocks=None):
    helpers.initialize()

    with gr.Blocks(analytics_enabled = False) as control_ui:
        prompt, styles, negative, btn_generate, btn_reprocess, btn_paste, btn_extra, prompt_counter, btn_prompt_counter, negative_counter, btn_negative_counter, btn_scheduler = ui_sections.create_toprow(
            is_img2img=False,
            id_part='control',
            schedule_visible=True,
        )
        prompt_img = gr.File(label="", elem_id="control_prompt_image", file_count="single", type="binary", visible=False)
        prompt_img.change(fn=images.image_data, inputs=[prompt_img], outputs=[prompt, prompt_img])

        with gr.Group(elem_id="control_interface"):

            with gr.Row(elem_id='control_status'):
                result_txt = gr.HTML(elem_classes=['control-result'], elem_id='control-result')

            with gr.Row(elem_id='control_settings', elem_classes=['settings-column']):

                state = gr.Textbox(value='', visible=False)

                with gr.Accordion(open=False, label="Input", elem_id="control_input", elem_classes=["small-accordion"]):
                    with gr.Row():
                        input_type = gr.Radio(label="Use init image", choices=['No: Control only', '1st: Same as control', '2nd: Separate image'], value='No: Control only', type='index', elem_id='control_input_type')
                    with gr.Row():
                        denoising_strength = gr.Slider(minimum=0.00, maximum=0.99, step=0.01, label='Denoising strength', value=0.30, elem_id="control_input_denoising_strength")
                        skip_processing = gr.Checkbox(label="Skip input processing", value=False, elem_id="control_input_skip_processing")

                with gr.Accordion(open=False, label="Size", elem_id="control_size", elem_classes=["small-accordion"]):
                    with gr.Tabs():
                        with gr.Tab('Initial'):
                            resize_mode_before, resize_name_before, resize_context_before, width_before, height_before, scale_by_before, selected_scale_tab_before = ui_sections.create_resize_inputs('control_before', [], accordion=False, latent=True, prefix='before')
                        with gr.Tab('Post'):
                            resize_mode_after, resize_name_after, resize_context_after, width_after, height_after, scale_by_after, selected_scale_tab_after = ui_sections.create_resize_inputs('control_after', [], accordion=False, latent=False, prefix='after')
                        with gr.Tab('Mask'):
                            resize_mode_mask, resize_name_mask, resize_context_mask, width_mask, height_mask, scale_by_mask, selected_scale_tab_mask = ui_sections.create_resize_inputs('control_mask', [], accordion=False, latent=False, prefix='mask')

                with gr.Accordion(open=False, label="Sampler", elem_id="control_sampler", elem_classes=["small-accordion"]):
                    steps, sampler_index = ui_sections.create_sampler_and_steps_selection(None, "control")
                    ui_sections.create_sampler_options('control')

                batch_count, batch_size = ui_sections.create_batch_inputs('control', accordion=True)

                seed, reuse_seed = ui_sections.create_seed_inputs('control')
                ui_common.reuse_seed(seed, reuse_seed)

                mask_controls = masking.create_segment_ui()

                cfg_name, cfg_scale, cfg_image, cfg_rescale, cfg_start, cfg_stop, cfg_true, cfg_adaptive = ui_guidance.create_guidance_inputs('control')
                vae_type, tiling, hidiffusion, clip_skip = ui_sections.create_advanced_inputs('control')
                grading_brightness, grading_contrast, grading_saturation, grading_hue, grading_gamma, grading_sharpness, grading_color_temp, grading_shadows, grading_midtones, grading_highlights, grading_clahe_clip, grading_clahe_grid, grading_shadows_tint, grading_highlights_tint, grading_split_tone_balance, grading_vignette, grading_grain, grading_lut_file, grading_lut_strength = ui_sections.create_color_inputs('control')
                hdr_mode, hdr_brightness, hdr_color, hdr_sharpen, hdr_clamp, hdr_boundary, hdr_threshold, hdr_maximize, hdr_max_center, hdr_max_boundary, hdr_color_picker, hdr_tint_ratio, hdr_apply_hires = ui_sections.create_latent_inputs('control')

                with gr.Accordion(open=False, label="Video", elem_id="control_video", elem_classes=["small-accordion"]):
                    with gr.Row():
                        video_skip_frames = gr.Slider(minimum=0, maximum=100, step=1, label='Skip input frames', value=0, elem_id="control_video_skip_frames")
                    with gr.Row():
                        from modules.ui_sections import create_video_inputs
                        video_type, video_duration, video_loop, video_pad, video_interpolate = create_video_inputs(tab='control')

                enable_hr, hr_sampler_index, hr_denoising_strength, hr_resize_mode, hr_resize_context, hr_upscaler, hr_force, hr_second_pass_steps, hr_scale, hr_resize_x, hr_resize_y, refiner_steps, refiner_start, refiner_prompt, refiner_negative = ui_sections.create_hires_inputs('control')
                detailer_enabled, detailer_prompt, detailer_negative, detailer_steps, detailer_strength, detailer_resolution, detailer_classes = shared.detailer.ui('control')

            with gr.Row():
                override_script_name = gr.State(value='', visible=False, elem_id='control_override_script_name')
                override_script_args = gr.State(value='', visible=False, elem_id='control_override_script_args')
                override_settings = ui_common.create_override_inputs('control')

            with gr.Row(variant='compact', elem_id="control_extra_networks", elem_classes=["extra_networks_root"], visible=False) as extra_networks_ui:
                from modules import ui_extra_networks
                extra_networks_ui = ui_extra_networks.create_ui(extra_networks_ui, btn_extra, 'control', skip_indexing=shared.opts.extra_network_skip_indexing)
                timer.startup.record('ui-networks')

            with gr.Row(elem_id='control-inputs'):
                with gr.Column(scale=9, elem_id='control-input-column', visible=True) as _column_input:
                    gr.HTML('<span id="control-input-button">Input</p>')
                    with gr.Tabs(elem_classes=['control-tabs'], elem_id='control-tab-input'):
                        input_mode = gr.Label(value='select', visible=False)
                        with gr.Tab('Image', id='in-image') as tab_image:
                            if (installer.version['kanvas'] == 'disabled') or (installer.version['kanvas'] == 'unavailable'):
                                log.warning(f'Kanvas: status={installer.version["kanvas"]}')
                                input_image = gr.Image(label="Input", show_label=False, type="pil", interactive=True, tool="editor", height=gr_height, image_mode='RGB', elem_id='control_input_select', elem_classes=['control-image'])
                            else:
                                input_image = gr.HTML(value='<h1 style="text-align:center;color:var(--color-error);margin:1em;">Kanvas not initialized</h1>', elem_id='kanvas-container')
                            input_changed = gr.Button('Kanvas change', elem_id='kanvas-change-button', visible=False)
                            btn_caption = ui_sections.create_caption_button('control', what='input')
                        with gr.Tab('Video', id='in-video') as tab_video:
                            input_video = gr.Video(label="Input", show_label=False, interactive=True, height=gr_height, elem_classes=['control-image'])
                        with gr.Tab('Batch', id='in-batch') as tab_batch:
                            input_batch = gr.File(label="Input", show_label=False, file_count='multiple', file_types=['image'], interactive=True, height=gr_height)
                        with gr.Tab('Folder', id='in-folder') as tab_folder:
                            input_folder = gr.File(label="Input", show_label=False, file_count='directory', file_types=['image'], interactive=True, height=gr_height)
                with gr.Column(scale=9, elem_id='control-init-column', visible=False) as column_init:
                    gr.HTML('<span id="control-init-button">Init input</p>')
                    if (installer.version['kanvas'] == 'disabled') or (installer.version['kanvas'] == 'unavailable'):
                        init_image = gr.Image(label="Input", show_label=False, type="pil", interactive=True, tool="editor", height=gr_height, elem_classes=['control-image'])
                    else:
                        init_image = gr.HTML(value='<h1 style="text-align:center;color:var(--color-error);margin:1em;">Kanvas not initialized</h1>', elem_id='kanvas-container')
                with gr.Column(scale=9, elem_id='control-output-column', visible=True) as _column_output:
                    gr.HTML('<span id="control-output-button">Output</p>')
                    with gr.Tabs(elem_classes=['control-tabs'], elem_id='control-tab-output') as output_tabs:
                        with gr.Tab('Gallery', id='out-gallery'):
                            output_gallery, _output_gen_info, _output_html_info, _output_html_info_formatted, output_html_log = ui_common.create_output_panel("control", preview=False, prompt=prompt, height=gr_height, result_info=result_txt, html_log_val=return_stats())
                        with gr.Tab('Image', id='out-image'):
                            output_image = gr.Image(label="Output", show_label=False, type="pil", interactive=False, tool="editor", height=gr_height, elem_id='control_output_image', elem_classes=['control-image'])
                        with gr.Tab('Video', id='out-video'):
                            output_video = gr.Video(label="Output", show_label=False, height=gr_height, elem_id='control_output_video', elem_classes=['control-image'])

            from modules.ui_control_elements import create_ui_elements
            create_ui_elements(units, result_txt, output_gallery)

            with gr.Row(elem_id="control_script_container"):
                input_script_args = scripts_manager.scripts_current.setup_ui(parent='control', accordion=True)

            # hidden button to update gradio control values
            for u in units:
                controls.extend(u.controls)
            btn_update = gr.Button('Update', interactive=True, visible=False, elem_id='control_update')
            btn_update.click(fn=get_units, inputs=controls, outputs=[], show_progress='hidden', queue=False)

            input_type.change(fn=lambda x: gr.update(visible=x == 2), inputs=[input_type], outputs=[column_init])
            btn_prompt_counter.click(
                fn=call_queue.wrap_queued_call(ui_common.update_token_counter),
                inputs=[prompt],
                outputs=[prompt_counter],
                show_progress = 'hidden',
            )
            btn_negative_counter.click(
                fn=call_queue.wrap_queued_call(ui_common.update_token_counter),
                inputs=[negative],
                outputs=[negative_counter],
                show_progress = 'hidden',
            )

            image_inputs = 5 * [input_image, init_image] # need to repeat controls for kanvas and non-kanvas modes
            select_dict = dict(
                fn=helpers.select_input,
                _js="controlInputMode",
                inputs=[input_mode, input_type, input_video, input_batch, input_folder] + image_inputs,
                outputs=[output_tabs, result_txt, width_before, height_before],
                show_progress='hidden',
                queue=False,
            )

            input_changed.click(**select_dict)
            btn_caption.click(**select_dict) # need to fetch input first
            btn_caption.click(fn=helpers.caption, inputs=[], outputs=[prompt])

            prompt.submit(**select_dict)
            negative.submit(**select_dict)
            btn_generate.click(**select_dict)
            btn_scheduler.click(**select_dict)

            for ctrl in [input_image, input_video, input_batch, input_folder, init_image, tab_image, tab_video, tab_batch, tab_folder]:
                if hasattr(ctrl, 'change'):
                    ctrl.change(**select_dict)
                if hasattr(ctrl, 'clear'):
                    ctrl.clear(**select_dict)

            chat_fields = [
                ('prompt', prompt), ('negative_prompt', negative), ('styles', styles),
                ('steps', steps), ('sampler_name', sampler_index), ('seed', seed),
                ('cfg_name', cfg_name), ('cfg_scale', cfg_scale), ('cfg_image', cfg_image),
                ('cfg_rescale', cfg_rescale), ('cfg_start', cfg_start), ('cfg_stop', cfg_stop),
                ('cfg_true', cfg_true), ('cfg_adaptive', cfg_adaptive),
                ('clip_skip', clip_skip), ('vae_type', vae_type), ('tiling', tiling), ('hidiffusion', hidiffusion),
                ('denoising_strength', denoising_strength),
                ('resize_mode_before', resize_mode_before), ('resize_name_before', resize_name_before),
                ('resize_context_before', resize_context_before), ('width_before', width_before),
                ('height_before', height_before), ('scale_by_before', scale_by_before),
                ('resize_mode_after', resize_mode_after), ('resize_name_after', resize_name_after),
                ('resize_context_after', resize_context_after), ('width_after', width_after),
                ('height_after', height_after), ('scale_by_after', scale_by_after),
                ('batch_count', batch_count), ('batch_size', batch_size),
            ]
            init_chat_send(chat_fields, input_script_args)

            tabs_state = gr.Textbox(value='none', visible=False)
            input_fields = [
                input_type,
                prompt, negative, styles,
                steps, sampler_index,
                seed,
                cfg_name, cfg_scale, cfg_image, cfg_rescale, cfg_start, cfg_stop, cfg_true, cfg_adaptive,
                clip_skip, vae_type, tiling, hidiffusion,
                detailer_enabled, detailer_prompt, detailer_negative, detailer_steps, detailer_strength, detailer_resolution, detailer_classes,
                hdr_mode, hdr_brightness, hdr_color, hdr_sharpen, hdr_clamp, hdr_boundary, hdr_threshold, hdr_maximize, hdr_max_center, hdr_max_boundary, hdr_color_picker, hdr_tint_ratio, hdr_apply_hires,
                grading_brightness, grading_contrast, grading_saturation, grading_hue, grading_gamma, grading_sharpness, grading_color_temp,
                grading_shadows, grading_midtones, grading_highlights, grading_clahe_clip, grading_clahe_grid,
                grading_shadows_tint, grading_highlights_tint, grading_split_tone_balance,
                grading_vignette, grading_grain, grading_lut_file, grading_lut_strength,
                resize_mode_before, resize_name_before, resize_context_before, width_before, height_before, scale_by_before, selected_scale_tab_before,
                resize_mode_after, resize_name_after, resize_context_after, width_after, height_after, scale_by_after, selected_scale_tab_after,
                resize_mode_mask, resize_name_mask, resize_context_mask, width_mask, height_mask, scale_by_mask, selected_scale_tab_mask,
                denoising_strength, skip_processing, batch_count, batch_size,
                enable_hr, hr_sampler_index, hr_denoising_strength, hr_resize_mode, hr_resize_context, hr_upscaler, hr_force, hr_second_pass_steps, hr_scale, hr_resize_x, hr_resize_y, refiner_steps,
                refiner_start, refiner_prompt, refiner_negative,
                video_skip_frames, video_type, video_duration, video_loop, video_pad, video_interpolate,
                override_script_name, override_script_args, override_settings,
            ]

            output_fields = [
                output_image,
                output_video,
                output_gallery,
                result_txt,
                output_html_log,
            ]

            if use_generator:
                generate_fn = generate_click_generator
            elif use_async:
                generate_fn = generate_click_async
            else:
                generate_fn = generate_click

            control_dict = dict(
                fn=generate_fn,
                _js="submit_control",
                inputs=[tabs_state, state, tabs_state, tabs_state] + input_fields + input_script_args,
                outputs=output_fields,
                show_progress='hidden',
            )
            prompt.submit(**control_dict)
            negative.submit(**control_dict)
            btn_generate.click(**control_dict)

            scheduler_dict = dict(
                fn=generate_fn,
                _js="submit_scheduler",
                inputs=[tabs_state, state, tabs_state, tabs_state] + input_fields + input_script_args,
                outputs=output_fields,
                show_progress='hidden',
            )
            btn_scheduler.click(**scheduler_dict)

            btn_reprocess[1].click(fn=processing_vae.reprocess, inputs=[output_gallery], outputs=[output_gallery]) # full-decode
            btn_reprocess[2].click(**control_dict) # hires-refine
            btn_reprocess[3].click(**control_dict) # face-restore

            paste_fields = [
                # prompt
                (prompt, "Prompt"),
                (negative, "Negative prompt"),
                (prompt, "Template"), # override prompt with template if available
                (negative, "Negative template"),
                (styles, "Styles"),
                # input
                (denoising_strength, "Denoising strength"),
                # size basic
                (width_before, "Size-1"),
                (height_before, "Size-2"),
                (resize_mode_before, "Resize mode"),
                (scale_by_before, "Resize scale"),
                # size control
                (width_before, "Size before-1"),
                (height_before, "Size before-2"),
                (resize_mode_before, "Size mode before"),
                (scale_by_before, "Size scale before"),
                (resize_name_before, "Size name before"),
                (width_after, "Size after-1"),
                (height_after, "Size after-2"),
                (resize_mode_after, "Size mode after"),
                (scale_by_after, "Size scale after"),
                (resize_name_after, "Size name after"),
                (width_mask, "Size mask-1"),
                (height_mask, "Size mask-2"),
                (resize_mode_mask, "Size mode mask"),
                (scale_by_mask, "Size scale mask"),
                (resize_name_mask, "Size name mask"),
                # sampler
                (sampler_index, "Sampler"),
                (steps, "Steps"),
                # batch
                (batch_count, "Batch-1"),
                (batch_size, "Batch-2"),
                # seed
                (seed, "Seed"),
                # mask
                (mask_controls[1], "Mask only"),
                (mask_controls[2], "Mask invert"),
                (mask_controls[3], "Mask blur"),
                (mask_controls[4], "Mask erode"),
                (mask_controls[5], "Mask dilate"),
                (mask_controls[6], "Mask auto"),
                # guidance
                (cfg_name, "CFG name"),
                (cfg_scale, "CFG scale"),
                (cfg_start, "CFG start"),
                (cfg_stop, "CFG stop"),
                (cfg_stop, "CFG end"),
                (cfg_image, "CFG image"),
                (cfg_image, "Image CFG scale"),
                (cfg_image, "Hires CFG scale"),
                (cfg_rescale, "CFG rescale"),
                # other
                (clip_skip, "CLiP-skip"),
                (vae_type, "VAE type"),
                (tiling, "Tiling"),
                (hidiffusion, "HiDiffusion"),
                # detailer
                (detailer_enabled, "Detailer"),
                (detailer_prompt, "Detailer prompt"),
                (detailer_negative, "Detailer negative"),
                (detailer_steps, "Detailer steps"),
                (detailer_strength, "Detailer strength"),
                (detailer_resolution, "Detailer resolution"),
                # second pass
                (enable_hr, "Second pass"),
                (enable_hr, "Refine"),
                (hr_denoising_strength, "Hires strength"),
                (hr_sampler_index, "Hires sampler"),
                (hr_resize_mode, "Hires mode"),
                (hr_resize_context, "Hires context"),
                (hr_upscaler, "Hires upscaler"),
                (hr_force, "Hires force"),
                (hr_second_pass_steps, "Hires steps"),
                (hr_scale, "Hires upscale"),
                (hr_scale, "Hires scale"),
                (hr_resize_x, "Hires fixed-1"),
                (hr_resize_y, "Hires fixed-2"),
                # refiner
                (refiner_start, "Refiner start"),
                (refiner_steps, "Refiner steps"),
                (refiner_prompt, "Refiner prompt"),
                (refiner_negative, "Refiner negative"),
                # pag
                (cfg_true, "CFG true"),
                (cfg_adaptive, "CFG adaptive"),
                # hidden
                *scripts_manager.scripts_control.infotext_fields
            ]
            generation_parameters_copypaste.add_paste_fields("control", input_image, paste_fields, override_settings)
            bindings = generation_parameters_copypaste.ParamBinding(paste_button=btn_paste, tabname="control", source_text_component=prompt, source_image_component=output_gallery)
            generation_parameters_copypaste.register_paste_params_button(bindings)

            if (installer.version['kanvas'] == 'disabled') or (installer.version['kanvas'] == 'unavailable'):
                masking.bind_controls([input_image], output_image)
            else:
                masking.bind_kanvas(input_image, output_image)

            if os.environ.get('SD_CONTROL_DEBUG', None) is not None: # debug only
                from modules.control.test import test_processors, test_controlnets, test_adapters, test_xs, test_lite
                gr.HTML('<br><h1>Debug</h1><br>')
                with gr.Row():
                    run_test_processors_btn = gr.Button(value="Test:Processors", variant='primary', elem_classes=['control-button'])
                    run_test_controlnets_btn = gr.Button(value="Test:ControlNets", variant='primary', elem_classes=['control-button'])
                    run_test_xs_btn = gr.Button(value="Test:ControlNets-XS", variant='primary', elem_classes=['control-button'])
                    run_test_adapters_btn = gr.Button(value="Test:Adapters", variant='primary', elem_classes=['control-button'])
                    run_test_lite_btn = gr.Button(value="Test:Control-LLLite", variant='primary', elem_classes=['control-button'])

                    run_test_processors_btn.click(fn=test_processors, inputs=[input_image], outputs=[output_image, output_video, output_gallery])
                    run_test_controlnets_btn.click(fn=test_controlnets, inputs=[prompt, negative, input_image], outputs=[output_image, output_video, output_gallery])
                    run_test_xs_btn.click(fn=test_xs, inputs=[prompt, negative, input_image], outputs=[output_image, output_video, output_gallery])
                    run_test_adapters_btn.click(fn=test_adapters, inputs=[prompt, negative, input_image], outputs=[output_image, output_video, output_gallery])
                    run_test_lite_btn.click(fn=test_lite, inputs=[prompt, negative, input_image], outputs=[output_image, output_video, output_gallery])

    ui_extra_networks.setup_ui(extra_networks_ui, output_gallery)
    return [(control_ui, 'Control', 'control')]
