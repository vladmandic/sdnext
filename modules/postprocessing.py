import os
from PIL import Image
from modules import shared, images, devices, errors, scripts_manager, scripts_postprocessing, infotext, call_queue
from modules.logger import log
from modules.shared import opts
from modules.paths import resolve_output_path


def run_postprocessing(extras_mode,
                       image,
                       image_folder: list[object],
                       input_dir,
                       output_dir,
                       video,
                       show_extras_results,
                       *args,
                       save_output: bool = True):
    # upscaler scripts run torch convolutions, so pin them to the shared gpu thread for a warm cuDNN cache
    return call_queue.run_on_gpu_thread(_run_postprocessing, extras_mode, image, image_folder, input_dir, output_dir, video, show_extras_results, *args, save_output=save_output)


def _run_postprocessing(extras_mode,
                       image,
                       image_folder: list[object],
                       input_dir,
                       output_dir,
                       video,
                       show_extras_results,
                       *args,
                       save_output: bool = True):
    devices.torch_gc()
    job_id = shared.state.begin('Process')

    def prepare_inputs(image):
        image_data = []
        image_names = []
        image_ext = []
        if extras_mode == 1: # process batch
            for img in image_folder:
                if isinstance(img, Image.Image):
                    image = img
                    fn = ''
                    ext = None
                else:
                    try:
                        image = Image.open(os.path.abspath(img.name))
                    except Exception as e:
                        log.error(f'Failed to open image: file="{img.name}" {e}')
                        continue
                    fn, ext = os.path.splitext(img.orig_name)
                image_data.append(image)
                image_names.append(fn)
                image_ext.append(ext)
            log.debug(f'Process: mode=batch inputs={len(image_folder)} images={len(image_data)}')
        elif extras_mode == 2: # process folder
            assert input_dir, 'input directory not selected'
            image_list = os.listdir(input_dir)
            for filename in image_list:
                fn = os.path.join(input_dir, filename)
                try:
                    image = Image.open(fn)
                except Exception as e:
                    log.error(f'Failed to open image: file="{fn}" {e}')
                    continue
                image_data.append(image)
                image_names.append(fn)
                image_ext.append(None)
            log.debug(f'Process: mode=folder inputs={input_dir} files={len(image_list)} images={len(image_data)}')
        elif extras_mode == 3: # process video
            pass
        else: # process image
            image_data.append(image)
            image_names.append(None)
            image_ext.append(None)
        return image_data, image_names, image_ext

    image_data, image_names, image_ext = prepare_inputs(image)

    if extras_mode == 2 and output_dir != '':
        outpath = output_dir
    else:
        outpath = resolve_output_path(opts.outdir_samples, opts.outdir_extras_samples)

    def process_images():
        outputs = []
        params = {}
        info = ''
        processed_images = []
        for image, name, ext in zip(image_data, image_names, image_ext, strict=False): # pylint: disable=redefined-argument-from-local
            log.debug(f'Process: image={image}')
            info = ''
            if shared.state.interrupted:
                log.debug('Postprocess interrupted')
                break
            if isinstance(image, str):
                try:
                    image = Image.open(image)
                except Exception as e:
                    log.error(f'Failed to open image: file="{image}" {e}')
                    continue
            if image is None:
                continue
            shared.state.textinfo = name
            pp = scripts_postprocessing.PostprocessedImage(image.convert("RGB"), output_dir=outpath, source_path=name, save_output=save_output)
            scripts_manager.scripts_postproc.run(pp, args)
            geninfo, items = images.read_info_from_image(image)
            params = infotext.parse(geninfo)
            for k, v in items.items():
                pp.image.info[k] = v
            if 'parameters' in items:
                info = items['parameters'] + ', '
            if (params.get('size-1', 0) != pp.image.width) or (params.get('size-2', 0) != pp.image.height):
                params['size-1'] = pp.image.width
                params['size-2'] = pp.image.height
                info += f"Size: {pp.image.width}x{pp.image.height}, "
            info = info + ", ".join([k if k == v else f'{k}: {infotext.quote(v)}' for k, v in pp.info.items() if v is not None])
            pp.image.info["postprocessing"] = info
            processed_images.append(pp.image)
            if save_output and getattr(pp, 'save_output', True):
                if opts.use_original_name_batch and name is not None:
                    forced_filename = os.path.splitext(os.path.basename(name))[0]
                    images.save_image(pp.image, path=outpath, extension=ext or opts.samples_format, info=info, grid=False, pnginfo_section_name="extras", existing_info=pp.image.info, forced_filename=forced_filename)
                else:
                    images.save_image(pp.image, path=outpath, extension=ext or opts.samples_format, info=info, grid=False, pnginfo_section_name="extras", existing_info=pp.image.info)
            if extras_mode != 2 or show_extras_results:
                outputs.append(pp.image)
            image.close()
        scripts_manager.scripts_postproc.postprocess(processed_images, args)
        return outputs, info, params

    def process_video():
        params = {}
        if not video or not isinstance(video, str) or not os.path.isfile(video):
            log.error(f'Process: mode=video file="{video}" not found')
            return None, f'video file not found: {video}', params
        log.debug(f'Process: video={video} {args}')
        shared.state.textinfo = video
        pp = scripts_postprocessing.PostprocessedImage(video=video)
        scripts_manager.scripts_postproc.run(pp, args)

        from modules.video import get_video_info
        params = get_video_info(pp.video)
        info = ', '.join([f'{k}: {v}' for k, v in params.items()])
        return pp.video, info, params

    if extras_mode == 3:
        try:
            video, info, params = process_video()
        except Exception as e:
            log.error(f'Process: mode=video {e}')
            errors.display(e, 'postprocessing video')
            video = None
            info = str(e)
            params = {}
        outputs = []
    else:
        try:
            outputs, info, params = process_images()
        except Exception as e:
            log.error(f'Process: mode=image {e}')
            errors.display(e, 'postprocessing image')
            outputs = []
            info = str(e)
            params = {}
        video = None

    devices.torch_gc()
    shared.state.end(job_id)
    return outputs, video, info, params


def run_extras(extras_mode, resize_mode, image, image_folder, input_dir, output_dir, video, show_extras_results, upscaling_resize, upscaling_resize_w, upscaling_resize_h, upscaling_crop, extras_upscaler_1, extras_upscaler_2, extras_upscaler_2_visibility, save_output: bool = True, script_args: dict | None = None):
    """old handler for API"""

    merged = {
        "Upscale": {
            "upscale_mode": resize_mode,
            "upscale_by": upscaling_resize,
            "upscale_to_width": upscaling_resize_w,
            "upscale_to_height": upscaling_resize_h,
            "upscale_crop": upscaling_crop,
            "upscaler_1_name": extras_upscaler_1,
            "upscaler_2_name": extras_upscaler_2,
            "upscaler_2_visibility": extras_upscaler_2_visibility,
        },
    }
    if script_args:
        for name, kvs in script_args.items():
            merged.setdefault(name, {}).update(kvs or {})
    args = scripts_manager.scripts_postproc.create_args_for_run(merged)

    return run_postprocessing(extras_mode, image, image_folder, input_dir, output_dir, video, show_extras_results, *args, save_output=save_output)
