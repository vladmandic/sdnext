import os
from modules import shared, model_quant
from modules.logger import log


debug = os.environ.get('SD_LOAD_DEBUG', None) is not None
CUSTOM_VAE_SUPPORTED = ['AutoencoderKLQwenImage', 'AutoencoderKLFlux2']


def _convert_qwen_vae_state_dict(state_dict, expected, config):
    def _qwen_vae_key(key, up_block_stride):
        parts = key.split('.')
        if parts[0] == 'conv1':
            return '.'.join(['quant_conv', *parts[1:]])
        if parts[0] == 'conv2':
            return '.'.join(['post_quant_conv', *parts[1:]])
        if parts[0] not in {'encoder', 'decoder'}:
            return None

        root = parts[0]
        if len(parts) >= 3 and parts[1] == 'conv1':
            return '.'.join([root, 'conv_in', *parts[2:]])
        if len(parts) >= 4 and parts[1] == 'head' and parts[2] in {'0', '2'}:
            return '.'.join([root, {'0': 'norm_out', '2': 'conv_out'}[parts[2]], *parts[3:]])

        if len(parts) >= 5 and parts[1] == 'middle':
            index = int(parts[2])
            if parts[3] == 'residual' and index in {0, 2}:
                target_layer = {'0': 'norm1', '2': 'conv1', '3': 'norm2', '6': 'conv2', 'shortcut': 'conv_shortcut'}.get(parts[4])
                if target_layer is not None:
                    suffix = [target_layer, *parts[5:]]
                    return '.'.join([root, 'mid_block', 'resnets', str(index // 2), *suffix])
            if index == 1:
                return '.'.join([root, 'mid_block', 'attentions', '0', *parts[3:]])
            return None

        if len(parts) >= 4 and root == 'encoder' and parts[1] == 'downsamples':
            index, component = int(parts[2]), parts[3]
            if component == 'residual':
                target_layer = {'0': 'norm1', '2': 'conv1', '3': 'norm2', '6': 'conv2'}.get(parts[4])
                if target_layer is not None:
                    return '.'.join([root, 'down_blocks', str(index), target_layer, *parts[5:]])
            if component == 'shortcut':
                return '.'.join([root, 'down_blocks', str(index), 'conv_shortcut', *parts[4:]])
            if component in {'resample', 'time_conv'}:
                return '.'.join([root, 'down_blocks', str(index), *parts[3:]])

        if len(parts) >= 4 and root == 'decoder' and parts[1] == 'upsamples':
            index, component = int(parts[2]), parts[3]
            block, item = divmod(index, up_block_stride)
            if component == 'residual':
                target_layer = {'0': 'norm1', '2': 'conv1', '3': 'norm2', '6': 'conv2'}.get(parts[4])
                if target_layer is not None:
                    return '.'.join([root, 'up_blocks', str(block), 'resnets', str(item), target_layer, *parts[5:]])
            if component == 'shortcut':
                return '.'.join([root, 'up_blocks', str(block), 'resnets', str(item), 'conv_shortcut', *parts[4:]])
            if component in {'resample', 'time_conv'} and item == up_block_stride - 1:
                return '.'.join([root, 'up_blocks', str(block), 'upsamplers', '0', *parts[3:]])
        return None

    if set(state_dict) == set(expected):
        return state_dict
    up_block_stride = int(config.get('num_res_blocks', 2)) + 2
    converted = {}
    for key, value in state_dict.items():
        converted_key = _qwen_vae_key(key, up_block_stride) or key
        if converted_key in converted:
            raise ValueError(f'duplicate VAE key after conversion: {converted_key}')
        converted[converted_key] = value
    return converted


def _convert_flux2_vae_state_dict(state_dict, expected, config):
    if set(state_dict) == set(expected):
        return state_dict
    from diffusers.loaders.single_file_model import SINGLE_FILE_LOADABLE_CLASSES

    entry = SINGLE_FILE_LOADABLE_CLASSES.get('AutoencoderKL')
    converter = entry.get('checkpoint_mapping_fn') if entry is not None else None
    if converter is None:
        raise ValueError('Diffusers AutoencoderKL checkpoint converter is unavailable')
    converted = converter(state_dict, config=config)
    converted.update({key: value for key, value in state_dict.items() if key.startswith('bn.')})
    for source, target in (('encoder.quant_conv', 'quant_conv'), ('decoder.post_quant_conv', 'post_quant_conv')):
        for suffix in ('weight', 'bias'):
            source_key, target_key = f'{source}.{suffix}', f'{target}.{suffix}'
            if source_key in state_dict and target_key not in converted:
                converted[target_key] = state_dict[source_key]
    return converted


def _flux2_vae_config(state_dict, config):
    decoder_channels = []
    num_up_blocks = len(config['up_block_types'])
    for index in range(num_up_blocks):
        source_key = f'decoder.up.{index}.block.0.conv1.weight'
        if source_key in state_dict:
            weight = state_dict[source_key]
        else:
            native_index = num_up_blocks - 1 - index
            native_key = f'decoder.up_blocks.{native_index}.resnets.0.conv1.weight'
            weight = state_dict.get(native_key)
        if weight is None:
            return config
        decoder_channels.append(int(weight.shape[0]))

    configured_channels = config.get('decoder_block_out_channels') or config['block_out_channels']
    if tuple(configured_channels) == tuple(decoder_channels):
        return config

    config = dict(config)
    config['decoder_block_out_channels'] = tuple(decoder_channels)
    log.info(f'Load model: type=AutoencoderKLFlux2 inferred decoder_block_out_channels={decoder_channels}')
    return config


def load_custom_vae(cls, filename, config, load_args, override_args, convert_state_dict, adjust_config=None):
    if not filename.lower().endswith('.safetensors'):
        raise ValueError(f'Load model: type={cls.__name__} custom VAE requires .safetensors')

    from safetensors.torch import load_file
    import torch

    state_dict = load_file(filename, device='cpu')
    if adjust_config is not None:
        config = adjust_config(state_dict, config)
    with torch.device('meta'):
        vae = cls.from_config(config, **override_args)

    expected = vae.state_dict()
    state_dict = convert_state_dict(state_dict, expected, config)

    missing = set(expected) - set(state_dict)
    unexpected = set(state_dict) - set(expected)
    if missing or unexpected:
        raise ValueError(
            f'Load model: type={cls.__name__} VAE checkpoint keys mismatch '
            f'missing={len(missing)} unexpected={len(unexpected)} '
            f'missing-sample={sorted(missing)[:5]} unexpected-sample={sorted(unexpected)[:5]}'
        )
    shape_mismatches = [
        key for key, value in state_dict.items()
        if tuple(value.shape) != tuple(expected[key].shape)
    ]
    if shape_mismatches:
        raise ValueError(
            f'Load model: type={cls.__name__} VAE checkpoint tensor shapes mismatch '
            f'count={len(shape_mismatches)} sample={shape_mismatches[:5]}'
        )

    vae.load_state_dict(state_dict, strict=True, assign=True)
    dtype = load_args.get('torch_dtype')
    if dtype is not None:
        vae = vae.to(dtype=dtype)
    return vae


def load_vae_override(pipe, load_config=None, override_cls=None, override_args=None):
    if override_args is None:
        override_args = {}
    if shared.state.interrupted:
        return
    if (shared.opts.sd_vae in [None, 'None', 'Default', 'Automatic']):
        return
    if (pipe is None) or (getattr(pipe, 'vae', None) is None):
        return
    if load_config is None:
        load_config = {}

    cls = override_cls or pipe.vae.__class__
    if cls.__name__ not in CUSTOM_VAE_SUPPORTED and not hasattr(cls, 'from_single_file'):
        log.error(f'Load model: vae="{shared.opts.sd_vae}" cls={cls.__name__} safetensors=unsupported')
        return
    load_args, quant_args = model_quant.get_dit_args(load_config, module='VAE')
    method = 'native' if cls.__name__ in CUSTOM_VAE_SUPPORTED else 'diffusers'
    log.info(f'Load model: vae="{shared.opts.sd_vae}" cls={cls.__name__} method={method} args={load_args} quant={quant_args}')
    try:
        fn = os.path.join(shared.opts.vae_dir, shared.opts.sd_vae)
        if cls.__name__ == 'AutoencoderKLQwenImage':
            vae = load_custom_vae(cls, fn, pipe.vae.config, load_args, override_args, convert_state_dict=_convert_qwen_vae_state_dict)
        elif cls.__name__ == 'AutoencoderKLFlux2':
            vae = load_custom_vae(cls, fn, pipe.vae.config, load_args, override_args, convert_state_dict=_convert_flux2_vae_state_dict, adjust_config=_flux2_vae_config)
        else:
            vae = cls.from_single_file(
                fn,
                cache_dir=shared.opts.hfcache_dir,
                **override_args,
                **load_args,
                **quant_args,
            )
        if vae is not None:
            pipe.vae = vae
    except Exception as e:
        log.error(f'Load model: vae="{shared.opts.sd_vae}" cls={cls.__name__} {e}')
        from modules import errors
        errors.display(e, 'Load')
