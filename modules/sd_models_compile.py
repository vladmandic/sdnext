import os
import time
import logging
import torch
from modules import shared, errors, devices, sd_models, sd_models_utils
from modules.logger import log
from installer import setup_logging

debug = os.environ.get('SD_COMPILE_DEBUG', None) is not None
debug_log = log.trace if debug else lambda *args, **kwargs: None
deepcache_worker = None
log_once = False


class CompiledModelState: # Used by OpenVINO, can be used with TensorRT or Olive
    def __init__(self):
        self.is_compiled = False
        self.model_hash_str = ""
        self.first_pass = True
        self.first_pass_refiner = True
        self.first_pass_vae = True
        self.height = 512
        self.width = 512
        self.batch_size = 1
        self.partition_id = 0
        self.cn_model = []
        self.lora_model = []
        self.compiled_cache = {}
        self.req_cache = {}
        self.partitioned_modules = {}


def ipex_optimize(sd_model, apply_to_components=True, op="Model"):
    try:
        t0 = time.time()
        import intel_extension_for_pytorch as ipex # pylint: disable=import-error, unused-import

        def ipex_optimize_model(model, op=None, sd_model=None): # pylint: disable=unused-argument
            model.eval()
            model.training = False
            if model.device.type != "meta":
                return_device = model.device
                model = ipex.optimize(model.to(devices.device),
                    dtype=devices.dtype,
                    inplace=True,
                    weights_prepack=False
                ).to(return_device) # pylint: disable=attribute-defined-outside-init
            else:
                model = ipex.optimize(model,
                    dtype=devices.dtype,
                    inplace=True,
                    weights_prepack=False
                ) # pylint: disable=attribute-defined-outside-init
            devices.torch_gc()
            return model

        if apply_to_components:
            sd_model = sd_models.apply_function_to_model(sd_model, ipex_optimize_model, shared.opts.ipex_optimize, op="ipex")
        else:
            sd_model = ipex_optimize_model(sd_model, op=op)

        t1 = time.time()
        log.info(f"{op} IPEX Optimize: time={t1-t0:.2f}")
    except Exception as e:
        log.warning(f"{op} IPEX Optimize: error: {e}")
    return sd_model


def optimize_openvino(sd_model, clear_cache=True):
    try:
        if clear_cache and shared.compiled_model_state is not None:
            shared.compiled_model_state.compiled_cache.clear()
            shared.compiled_model_state.req_cache.clear()
            shared.compiled_model_state.partitioned_modules.clear()
        if clear_cache or shared.compiled_model_state is None:
            shared.compiled_model_state = CompiledModelState()
            shared.compiled_model_state.is_compiled = True
            shared.compiled_model_state.first_pass = 'precompile' not in shared.opts.cuda_compile_options
            shared.compiled_model_state.first_pass_vae = 'precompile' not in shared.opts.cuda_compile_options
            shared.compiled_model_state.first_pass_refiner = 'precompile' not in shared.opts.cuda_compile_options
        sd_models.set_accelerate(sd_model)
    except Exception as e:
        log.warning(f"Model compile: task=OpenVINO: {e}")
    return sd_model


def compile_pruna(sd_model):
    import warnings
    from installer import install
    install('pruna')
    # pip install pruna[stable-fast] --extra-index-url https://prunaai.pythonanywhere.com/
    from pruna import smash, SmashConfig
    # https://docs.pruna.ai/en/stable/compression.html
    """
    cachers = ["fastercache", "deepcache", "fora", "pab"]
    compilers = ["stable_fast", "x_fast", "torch_compile"]
    factorizers = ["qkv_diffusers"]
    pruners = ["kvpress", "padding_pruning", "token_merging", "torch_structured", "torch_unstructured"]
    kernels = ["flash_attn3", "ring_attn", "sage_attn"]
    distillers = ["text_to_image_distillation_inplace_perp", "text_to_image_distillation_lora", "text_to_image_distillation_perp", "hyper"]
    enhancers = ["img2img_denoise", "realesrgan_upscale"]
    quants = ["c_generate", "c_translate", "c_whisper", "llama_cpp"]
    quantizers = ["gptq", "half", "hqq", "hqq_diffusers", "diffusers_int8", "awq", "torch_dynamic", "torchao"]
    """

    config_list = shared.opts.pruna_cachers + shared.opts.pruna_compilers + shared.opts.pruna_factorizers + shared.opts.pruna_pruners
    if len(config_list) == 0:
        log.warning(f"Model compile: task=pruna pipeline={sd_model.__class__.__name__} no algorithms selected")
        return sd_model
    config = SmashConfig(configuration=config_list, device=devices.device)
    log.info(f"Model compile: task=pruna pipeline={sd_model.__class__.__name__} config={config}")
    try:
        smashed_model = smash(
            model=sd_model,
            smash_config=config,
            experimental=shared.opts.pruna_experimental,
        )
        return smashed_model
    except Exception as e:
        log.error(f"Model compile: task=pruna pipeline={sd_model.__class__.__name__} error={e}")
        errors.display(e, 'Compile')
    finally:
        # re-silence warnings after pruna compile, as it enables a lot of warnings
        warnings.filterwarnings(action="ignore", category=DeprecationWarning)
        warnings.filterwarnings(action="ignore", category=FutureWarning)
        warnings.filterwarnings(action="ignore", category=UserWarning)
    return sd_model


def compile_onediff(sd_model):
    try:
        from onediff.infer_compiler import oneflow_compile

    except Exception as e:
        log.warning(f"Model compile: task=onediff {e}")
        return sd_model

    log.info(f"Model compile: task=onediff pipeline={sd_model.__class__.__name__} precompile={'precompile' in shared.opts.cuda_compile_options}")
    try:
        t0 = time.time()
        # For some reason compiling the text_encoder, when it is used by
        # the 'compel' package which sdnext uses, it becomes 100 times
        # slower as if it is recompiling every time.
        #sd_model.text_encoder = oneflow_compile(sd_model.text_encoder)
        #if hasattr(sd_model, 'text_endcoder_2'):
        #    sd_model.text_encoder_2 = oneflow_compile(sd_model.text_encoder_2)
        sd_model.unet = oneflow_compile(sd_model.unet)
        sd_model.vae.encoder = oneflow_compile(sd_model.vae.encoder)
        sd_model.vae.decoder = oneflow_compile(sd_model.vae.decoder)
        # How are Loras, Adaptors, and other things compiled

        # DW: I'm unclear whether this is also a problem with onediff
        # as it was for sfast.
        setup_logging() # compile messes with logging so reset is needed
        if 'precompile' in shared.opts.cuda_compile_options:
            log.debug("Model compile: task=onediff precompile")
            sd_model("dummy prompt")
        t1 = time.time()
        log.info(f"Model compile: task=onediff time={t1-t0:.2f}")
    except Exception as e:
        log.info(f"Model compile: task=onediff {e}")
    return sd_model


def compile_stablefast(sd_model):
    try:
        import sfast.compilers.stable_diffusion_pipeline_compiler as sf
    except Exception as e:
        log.warning(f'Model compile: task=stablefast: {e}')
        return sd_model
    config = sf.CompilationConfig.Default()
    try:
        config.enable_xformers = True
    except Exception:
        pass
    try:
        config.enable_triton = True
    except Exception:
        pass
    import warnings
    warnings.filterwarnings("ignore", category=torch.jit.TracerWarning)
    config.enable_cuda_graph = 'fullgraph' in shared.opts.cuda_compile_options
    config.enable_jit_freeze = shared.opts.diffusers_eval
    config.memory_format = torch.channels_last if shared.opts.opt_channelslast else torch.contiguous_format
    # config.trace_scheduler = False
    # config.enable_cnn_optimization
    # config.prefer_lowp_gemm
    log.debug(f"Model compile: task=stablefast config={config.__dict__} precompile={'precompile' in shared.opts.cuda_compile_options} {config}")
    try:
        t0 = time.time()
        sd_model = sf.compile(sd_model, config)
        sd_model.sfast = True
        setup_logging() # compile messes with logging so reset is needed
        if 'precompile' in shared.opts.cuda_compile_options:
            log.debug("Model compile: task=stablefast precompile")
            sd_model("dummy prompt")
        t1 = time.time()
        log.info(f"Model compile: task=stablefast config={config.__dict__} time={t1-t0:.2f}")
    except Exception as e:
        log.info(f"Model compile: task=stablefast {e}")
    return sd_model


def compile_torch(sd_model, apply_to_components=True, op="Model"):
    if shared.opts.cuda_compile_backend == 'torch-tweak':
        log.warning(f"{op} compile: task=torch-tweak supports pipeline components only")
        return sd_model
    try:
        global log_once # pylint: disable=global-statement
        t0 = time.perf_counter()
        import torch._dynamo # pylint: disable=unused-import,redefined-outer-name
        torch._dynamo.reset() # pylint: disable=protected-access
        is_repeated = hasattr(sd_model, 'compile_repeated_blocks') and 'repeated' in shared.opts.cuda_compile_options and not sd_model.__class__.__name__.startswith("Autoencoder")
        if not log_once:
            log_once = True
            log.debug(f"{op} compile: task=torch available={torch._dynamo.list_backends()}") # pylint: disable=protected-access
            log.debug(f"{op} compile: options={shared.opts.cuda_compile_options} mode={shared.opts.cuda_compile_mode} backend={shared.opts.cuda_compile_backend} repeated={is_repeated} components={apply_to_components} targets={shared.opts.cuda_compile}")

        compiled_components = []

        def torch_compile_model(model, op=None, sd_model=None): # pylint: disable=unused-argument
            name = model.__class__.__name__ if callable(model) else model.__name__
            if 'OptimizedModule' in name:
                log.warning('Model compile: task=torch model is already compiled')
                return model
            log.debug(f"Model compile: cls={name} apply")
            setup_logging() # compile messes with logging so reset is needed
            compiled_components.append(name)
            if is_repeated:
                model.compile_repeated_blocks(
                    mode=shared.opts.cuda_compile_mode,
                    backend=shared.opts.cuda_compile_backend,
                    fullgraph='fullgraph' in shared.opts.cuda_compile_options,
                    dynamic='dynamic' in shared.opts.cuda_compile_options,
                )
            elif hasattr(model, 'device') and model.device.type != "meta":
                return_device = model.device
                model = model.to(devices.device)
                model = torch.compile(
                    model,
                    mode=shared.opts.cuda_compile_mode,
                    backend=shared.opts.cuda_compile_backend,
                    fullgraph='fullgraph' in shared.opts.cuda_compile_options,
                    dynamic='dynamic' in shared.opts.cuda_compile_options,
                ).to(return_device)
            else:
                model = torch.compile(
                    model,
                    mode=shared.opts.cuda_compile_mode,
                    backend=shared.opts.cuda_compile_backend,
                    fullgraph='fullgraph' in shared.opts.cuda_compile_options,
                    dynamic='dynamic' in shared.opts.cuda_compile_options,
                )
            devices.torch_gc(force=True, reason='compile')
            setup_logging() # compile messes with logging so reset is needed
            return model

        if shared.opts.cuda_compile_backend == "openvino_fx" or shared.opts.cuda_compile_backend == "openvino":
            sd_model = optimize_openvino(sd_model, clear_cache=apply_to_components)
        elif shared.opts.cuda_compile_backend == "olive-ai":
            if shared.compiled_model_state is None:
                shared.compiled_model_state = CompiledModelState()
            return sd_model
        elif shared.opts.cuda_compile_backend ==  "migraphx":
            pass # pylint: disable=unused-import
        verbose = debug or 'verbose' in shared.opts.cuda_compile_options
        log_level = logging.WARNING if verbose else logging.CRITICAL # pylint: disable=protected-access

        # configure torch.dynamo
        if hasattr(torch, '_logging'):
            torch._logging.set_logs(dynamo=log_level, aot=log_level, inductor=log_level) # pylint: disable=protected-access
            setup_logging() # dynamo messes with logging so reset is needed
        torch._dynamo.config.verbose = verbose # pylint: disable=protected-access
        torch._dynamo.config.suppress_errors = not verbose # pylint: disable=protected-access
        if 'dynamic' in shared.opts.cuda_compile_options:
            torch._dynamo.config.capture_dynamic_output_shape_ops = True # pylint: disable=protected-access

        # configure torch.inductor
        try:
            import torch._inductor.config
            torch._inductor.config.conv_1x1_as_mm = True # pylint: disable=protected-access
            torch._inductor.config.coordinate_descent_tuning = True # pylint: disable=protected-access
            torch._inductor.config.epilogue_fusion = False # pylint: disable=protected-access
            torch._inductor.config.coordinate_descent_check_all_directions = True # pylint: disable=protected-access
            torch._inductor.config.use_mixed_mm = True # pylint: disable=protected-access
            # torch._inductor.config.force_fuse_int_mm_with_mul = True # pylint: disable=protected-access
        except Exception as e:
            log.error(f"{op} compile: torch inductor config error: {e}")

        if apply_to_components:
            sd_model = sd_models.apply_function_to_model(sd_model, function=torch_compile_model, options=shared.opts.cuda_compile, op="compile")
        else:
            sd_model = torch_compile_model(sd_model, op=op)

        if apply_to_components and 'precompile' in shared.opts.cuda_compile_options:
            try:
                log.debug(f"{op} compile: precompile start")
                sd_model("dummy prompt")
            except Exception:
                pass

        t1 = time.perf_counter()
        log.info(f"{op} compile: task=torch components={compiled_components} time={t1-t0:.2f}")
    except Exception as e:
        log.warning(f"{op} compile: task=torch {e}")
        errors.display(e, 'Compile')
    return sd_model


def check_deepcache(enable: bool):
    if deepcache_worker is not None:
        if enable:
            deepcache_worker.enable()
        else:
            deepcache_worker.disable()


def compile_deepcache(sd_model):
    global deepcache_worker # pylint: disable=global-statement
    if not hasattr(sd_model, 'unet'):
        log.warning(f'Model compile: task=deepcache pipeline={sd_model.__class__} not supported')
        return sd_model
    try:
        from DeepCache import DeepCacheSDHelper
    except Exception as e:
        log.warning(f'Model compile: task=deepcache {e}')
        return sd_model
    log.debug(f"Model compile: task=deepcache pipeline={sd_model.__class__.__name__} interval={shared.opts.deep_cache_interval}")
    t0 = time.time()
    check_deepcache(False)
    deepcache_worker = DeepCacheSDHelper(pipe=sd_model)
    deepcache_worker.set_params(cache_interval=shared.opts.deep_cache_interval, cache_branch_id=0)
    t1 = time.time()
    log.info(f"Model compile: task=deepcache config={deepcache_worker.params} time={t1-t0:.2f}")
    # config={'cache_interval': 3, 'cache_layer_id': 0, 'cache_block_id': 0, 'skip_mode': 'uniform'} time=0.00
    return sd_model


def compile_diffusers(sd_model, apply_to_components=True, op="Model"):
    if shared.opts.cuda_compile_backend == 'none':
        log.warning(f'{op} compile enabled but no backend specified')
        return sd_model
    t0 = time.time()
    log.info(f"{op} compile: component={sd_model.__class__.__name__} backend={shared.opts.cuda_compile_backend} options={shared.opts.cuda_compile_options}")
    if shared.opts.cuda_compile_backend == 'onediff':
        sd_model = compile_onediff(sd_model)
        log.debug(f"{op} compile: task=onediff time={time.time()-t0:.2f}")
    elif shared.opts.cuda_compile_backend == 'stable-fast':
        sd_model = compile_stablefast(sd_model)
        log.debug(f"{op} compile: task=stablefast time={time.time()-t0:.2f}")
    elif shared.opts.cuda_compile_backend == 'deep-cache':
        sd_model = compile_deepcache(sd_model)
        log.debug(f"{op} compile: task=deepcache time={time.time()-t0:.2f}")
    elif shared.opts.cuda_compile_backend == 'pruna':
        sd_model = compile_pruna(sd_model)
        log.debug(f"{op} compile: task=pruna time={time.time()-t0:.2f}")
    elif shared.opts.cuda_compile_backend == 'torch-tweak':
        from modules.intel.torch_tweak import compile_torch_tweak
        sd_model = compile_torch_tweak(sd_model, shared.opts.cuda_compile, apply_to_components, shared.opts.diffusers_offload_mode)
        log.debug(f"{op} compile: task=torch-tweak time={time.time()-t0:.2f}")
    else:
        check_deepcache(False)
        sd_model = compile_torch(sd_model, apply_to_components=apply_to_components, op=op)
    return sd_model


def set_openvino_overrides():
    overrides = []
    if "Model" not in shared.opts.cuda_compile:
        if 'LoRA' in shared.opts.cuda_compile:
            shared.opts.cuda_compile = []
        else:
            shared.opts.cuda_compile.append("Model")
            overrides.append("compile=model")
    if shared.opts.cuda_compile_backend != shared.opts.openvino_compile_backend:
        shared.opts.cuda_compile_backend = shared.opts.openvino_compile_backend
        overrides.append(f"backend={shared.opts.openvino_compile_backend}")
    if shared.opts.diffusers_offload_mode != "none":
        shared.opts.diffusers_offload_mode = "none"
        overrides.append("offload=none")
    if not shared.opts.lora_force_diffusers:
        shared.opts.lora_force_diffusers = True
        overrides.append("lora=diffusers")
    if not shared.opts.lora_fuse_diffusers:
        shared.opts.lora_fuse_native = False
        shared.opts.lora_fuse_diffusers = True
        overrides.append("lora=fuse")
    if len(overrides) > 0:
        log.warning(f"OpenVINO setting override: {overrides}")


def openvino_recompile_model(p, hires=False, refiner=False): # recompile if a parameter changes # pylint: disable=unused-argument
    if (shared.opts.cuda_compile_backend == "openvino_fx" or shared.opts.cuda_compile_backend == "openvino") and ('Model' in shared.opts.cuda_compile):
        compile_height = p.height if not hires and hasattr(p, 'height') else p.hr_upscale_to_y
        compile_width = p.width if not hires and hasattr(p, 'width') else p.hr_upscale_to_x
        if shared.compiled_model_state is None:
            log.warning("OpenVINO: Compile Model State is not found")
        else:
            shared.compiled_model_state.height = compile_height
            shared.compiled_model_state.width = compile_width
            shared.compiled_model_state.batch_size = p.batch_size


def openvino_post_compile(op="base"): # delete unet after OpenVINO compile
    if (shared.opts.cuda_compile_backend == "openvino_fx" or shared.opts.cuda_compile_backend == "openvino") and 'Model' in shared.opts.cuda_compile:
        if shared.compiled_model_state.first_pass and op == "base":
            shared.compiled_model_state.first_pass = False
            if not shared.opts.openvino_disable_memory_cleanup and hasattr(shared.sd_model, "unet"):
                shared.sd_model.unet.apply(sd_models_utils.convert_to_faketensors)
                devices.torch_gc(force=True)
        if shared.compiled_model_state.first_pass_refiner and op == "refiner":
            shared.compiled_model_state.first_pass_refiner = False
            if not shared.opts.openvino_disable_memory_cleanup and hasattr(shared.sd_refiner, "unet"):
                shared.sd_refiner.unet.apply(sd_models_utils.convert_to_faketensors)
                devices.torch_gc(force=True)


def update_compile_times():
    from modules.timer import dynamo
    dynamo.reset()
    try:
        from torch._dynamo.utils import compile_times, reset_frame_count
        raw_str = compile_times()
        reset_frame_count()
    except Exception:
        return
    lines = raw_str.strip().split('\n')
    # parsed = []
    for line in lines:
        if not line or 'TorchDynamo compilation metrics' in line or 'Function, Runtimes' in line:
            continue
        parts = line.split(',')
        fn = parts[0].strip()
        try:
            times = [float(t.strip()) for t in parts[1:] if t.strip()]
            if times:
                dynamo.add(fn, round(sum(times), 2))
        except ValueError:
            continue
