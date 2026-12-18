import os
import copy
import enum
import json
from collections import namedtuple
from pathlib import Path
import torch
from modules import files_cache, hashes, shared, sd_checkpoint


NetworkWeights = namedtuple('NetworkWeights', ['network_key', 'sd_key', 'w', 'sd_module'])
metadata_tags_order = {"ss_sd_model_name": 1, "ss_resolution": 2, "ss_clip_skip": 3, "ss_num_train_images": 10, "ss_tag_frequency": 20}


class SdVersion(enum.Enum):
    Unknown = 1
    SD1 = 2
    SD2 = 3
    SD3 = 3
    SDXL = 4
    SC = 5
    F1 = 6
    HV = 7
    CHROMA = 8


def hash_cache_key(filename: str) -> str:
    path = Path(os.path.abspath(filename))
    root = files_cache.real_path(shared.cmd_opts.lora_dir)
    if root and path.is_relative_to(root):
        path = path.relative_to(root)
    # Keep the loader kind and separate file paths from legacy basename keys.
    return f'lora/file/{path.as_posix()}'


class NetworkOnDisk:
    def __init__(self, name: str, filename: str):
        self.shorthash = None
        self.hash = None
        self.name: str = name
        self.filename: str = filename
        if filename.startswith(shared.cmd_opts.lora_dir):
            # strip("/") missed Windows's leading backslash after the slice; normalize separators
            # so the registry key is one canonical form on every OS.
            rel = filename[len(shared.cmd_opts.lora_dir):].lstrip('/\\').replace('\\', '/')
            self.fullname = os.path.splitext(rel)[0] if rel else name
        else:
            self.fullname = name
        self.metadata = {}
        self.is_safetensors = os.path.splitext(filename)[1].lower() == ".safetensors"
        if self.is_safetensors:
            self.metadata = sd_checkpoint.read_metadata_from_safetensors(filename)
        if self.metadata:
            m = {}
            for k, v in sorted(self.metadata.items(), key=lambda x: metadata_tags_order.get(x[0], 999)):
                m[k] = v
            self.metadata = m
        self.alias = self.metadata.get('ss_output_name', self.name)
        key = hash_cache_key(filename)
        sha256 = hashes.sha256_from_cache(self.filename, key) or hashes.sha256_from_cache(self.filename, key, store='hashes-addnet') or self.metadata.get('sshs_model_hash')
        self.set_hash(sha256)
        self.sd_version = self.detect_version()

    def __str__(self):
        return f"NetworkOnDisk(name={self.name} filename={self.filename}"

    def detect_version(self):
        base = str(self.metadata.get('ss_base_model_version', "")).lower()
        # base.startswith("sd_1.5") # ostris/ai-toolkit uses this nearly-always and its wrong
        if base.startswith("sd_v1"):
            return 'sd1'
        if base.startswith("sdxl"):
            return 'xl'
        if base.startswith("stable_cascade"):
            return 'sc'
        if base.startswith("sd3") or base.startswith("3-5-"):
            return 'sd3'
        if base.startswith("flux2") or "klein" in base:
            return 'f2'
        if base.startswith("flux"):
            return 'f1'
        if base.startswith("hunyuan_video"):
            return 'hv'
        if base.startswith("chroma"):
            return 'chroma'
        if base.startswith('zimage'):
            return 'zimage'
        if base.startswith('anima'):
            return 'anima'
        if base.startswith('qwen'):
            return 'qwen'
        if base.startswith('krea2'):
            return 'krea2'
        if base.startswith('minimax'):
            return 'minimax'

        arch = str(self.metadata.get('modelspec.architecture', "")).lower()
        if arch.startswith("stable-diffusion-v1"):
            return 'sd1'
        if arch.startswith("stable-diffusion-xl"):
            return 'xl'
        if arch.startswith("stable-diffusion-2") or arch.startswith("stable-diffusion-v2"):
            return 'sd2'
        if arch.startswith("stable-diffusion-3") or arch.startswith("stable-diffusion-v3"):
            return 'sd3'
        if arch.startswith("stable-cascade"):
            return 'sc'
        if arch.startswith("flux2") or arch.startswith("flux-2") or ("klein" in arch):
            return 'f2'
        if arch.startswith("flux"):
            return 'f1'
        if arch.startswith("hunyuan-video"):
            return 'hv'
        if arch.startswith("chroma"):
            return 'chroma'
        if arch.startswith('wan'):
            return 'wan'
        if arch.startswith('anima'):
            return 'anima'
        if arch.startswith('krea2'):
            return 'krea2'
        if arch.startswith('pixart-sigma'):
            return 'pixart-sigma'

        metadata = json.dumps(self.metadata).lower()
        if 'z-image' in metadata:
            return 'zimage'
        if 'v1-5' in metadata:
            return 'sd1'
        if 'stable-diffusion-2-1' in metadata:
            return 'sd2'
        if 'minimax-h3' in metadata:
            return 'minimax'

        if str(self.metadata.get('ss_v2', "")) == "True":
            return 'sd2'

        if 'klein' in self.name.lower() or ('klein' in self.fullname.lower()):
            return 'f2'
        if 'flux' in self.name.lower():
            return 'f1'
        if 'xl' in self.name.lower():
            return 'xl'
        if 'chroma' in self.name.lower():
            return 'chroma'
        if 'anima' in self.name.lower():
            return 'anima'
        if 'qwen' in self.name.lower():
            return 'qwen'
        if 'wan' in self.name.lower():
            return 'wan'
        if 'minimax' in self.name.lower():
            return 'minimax'

        return ''

    def set_hash(self, v):
        self.hash = v or ''
        self.shorthash = self.hash[0:8]

    def read_hash(self):
        if not self.hash:
            self.set_hash(hashes.sha256(self.filename, hash_cache_key(self.filename), store='hashes-addnet' if self.is_safetensors else None) or '')

    def get_info(self):
        data = {}
        if shared.cmd_opts.no_metadata:
            return data
        if self.filename is not None:
            fn = os.path.splitext(self.filename)[0] + '.json'
            if os.path.exists(fn):
                data = shared.readfile(fn, silent=True, as_type="dict")
        return data

    def get_desc(self):
        if shared.cmd_opts.no_metadata:
            return None
        if self.filename is not None:
            fn = os.path.splitext(self.filename)[0] + '.txt'
            if os.path.exists(fn):
                with open(fn, encoding="utf-8") as file:
                    return file.read()
        return None

    def get_alias(self):
        return self.name


class Network:  # LoraModule
    def __init__(self, name, network_on_disk: NetworkOnDisk):
        self.name = name
        self.key = name # per-reference identity: the name for the first reference to a file, name#N for the Nth
        self.network_on_disk = network_on_disk
        self.te_multiplier = 1.0
        self.unet_multiplier = [1.0] * 3
        self.dyn_dim = None
        self.block_spec = None # raw lbw= value; per-layer factors resolve through lora_blocks
        self.components = None # module= and high/low components; None applies the network to every component
        self.pending_config = None # staged multipliers; network_activate promotes them after the removal pass so fuse removal subtracts the delta that was applied
        self.modules = {} # what the current request applies, keyed by layer name; select_layers narrows it to the requested components
        self.bound_modules = None # every module the file bound, kept once select_layers has run
        self.extras = {} # non-delta payloads a family carries, e.g. parallel heads
        self.mismatch = 0 # deltas dropped for not fitting their target module; try_load_chain refuses the file when non-zero
        self.bundle_embeddings = {}
        self.mtime = None
        self.mentioned_name = None
        self.tags = None
        """the text that was used to add the network to prompt - can be either name or an alias"""

    def bound(self):
        """Every module the file bound, whichever layers the current request applies."""
        return self.modules if self.bound_modules is None else self.bound_modules

    def select_layers(self, layers, aliases=None):
        """Apply only the bound modules on ``layers``, plus ``aliases`` re-targeted onto other layers; None applies every bound module."""
        self.bound_modules = self.bound()
        self.modules = self.bound_modules if layers is None else {key: module for key, module in self.bound_modules.items() if key in layers}
        if aliases:
            self.modules = {**self.modules, **aliases}

    def clone(self):
        """A copy for one reference to the file: shares the bound weights, owns its settings, component view and identity."""
        net = copy.copy(self)
        net.pending_config = None
        net.components = None
        net.bound_modules = None
        net.modules = copy_modules(self.bound(), net)
        return net


def copy_modules(modules, net):
    """Shallow copies of ``modules`` bound to ``net``, sharing the weights; split DoRA groups are rebuilt from the copies."""
    groups = {}
    copies = {}
    for key, module in modules.items():
        twin = copy.copy(module)
        twin.network = net
        if getattr(module, 'dora_group', None) is not None:
            groups.setdefault(id(module.dora_group), DoraGroup()).add(twin)
        copies[key] = twin
    return copies


def column_norms(merged):
    """Norm of every input column over the remaining axes, as ``(in,)``."""
    return merged.transpose(0, 1).reshape(merged.shape[1], -1).norm(dim=1)


class DoraGroup:
    """The modules of one fused weight that share a per-input DoRA magnitude.

    The magnitude rescales each input column of the fused weight, so its norm
    runs over the rows of every member. The first member asked in a pass sums
    the squared column norms of all members' merged weights; the rest reuse it.
    """

    def __init__(self):
        self.members = []
        self.token = None
        self.norms = None

    def add(self, module):
        module.dora_group = self
        self.members.append(module)

    def column_norms(self, member, merged):
        from modules.lora import lora_common as l
        if l.pass_token is not None and self.token is l.pass_token:
            return self.norms.to(merged.device, merged.dtype)
        from modules.lora.lora_apply import pristine_weight
        total = column_norms(merged.float()).square()
        for other in self.members:
            if other is member:
                continue
            base = pristine_weight(other.sd_module).to(merged.device, merged.dtype)
            total += column_norms((base + other.scaled_delta(base).reshape(base.shape)).float()).square()
        self.norms = total.sqrt().to(merged.dtype)
        self.token = l.pass_token
        return self.norms


class NetworkModule:
    weight_dependent = False # the family's delta is a function of the target weight

    def __init__(self, net: Network, weights: NetworkWeights):
        self.network = net
        self.network_key = weights.network_key
        self.sd_key = weights.sd_key
        self.sd_module = weights.sd_module
        self.shape = None
        if hasattr(self.sd_module, 'weight'):
            if hasattr(self.sd_module, "sdnq_dequantizer"):
                self.shape = self.sd_module.sdnq_dequantizer.original_shape
            else:
                self.shape = self.sd_module.weight.shape
        self.dim = None
        self.bias = weights.w.get("bias")
        if self.bias is None and "bias_indices" in weights.w:
            # LyCORIS extraction with use_bias: the sparse weight-shaped
            # remainder of the SVD extraction ("bias" is historical naming),
            # stored COO with int16 indices. Kept sparse; finalize_updown's
            # dense += sparse materializes it per module at apply time.
            self.bias = torch.sparse_coo_tensor(
                weights.w["bias_indices"].to(torch.long),
                weights.w["bias_values"],
                tuple(weights.w["bias_size"]),
            )
        self.alpha = weights.w["alpha"].item() if "alpha" in weights.w else None
        self.scale = weights.w["scale"].item() if "scale" in weights.w else None
        self.dora_scale = weights.w.get("dora_scale", None)
        self.dora_norm_dims = (len(self.shape) - 1) if self.shape is not None else None
        self.dora_group = None # set by DoraGroup.add when a per-input magnitude is shared across split targets
        self.decompose = True # off while scaled_delta reads the delta ahead of the decomposition

    def multiplier(self):
        unet_multiplier =3 * [self.network.unet_multiplier] if not isinstance(self.network.unet_multiplier, list) else self.network.unet_multiplier
        if self.sd_key.startswith('lora_te'):
            base = self.network.te_multiplier
        elif "down_blocks" in self.sd_key:
            base = unet_multiplier[0]
        elif "mid_block" in self.sd_key:
            base = unet_multiplier[1]
        elif "up_blocks" in self.sd_key:
            base = unet_multiplier[2]
        else:
            base = unet_multiplier[0]
        if getattr(self.network, 'block_spec', None) is None: # per-block strength is off for this network; no shared access on this path
            return base
        from modules.lora import lora_blocks
        return base * lora_blocks.factor(self.sd_key, self.network)

    def depends_on_weight(self):
        """True when the delta is a function of the target weight; apply and removal then need the pristine one."""
        return self.weight_dependent or self.dora_scale is not None

    def scaled_delta(self, target):
        """The delta with alpha applied, before decomposition and strength."""
        self.decompose = False
        try:
            updown, _ = self.calc_updown(target)
        finally:
            self.decompose = True
        return updown

    def calc_scale(self):
        if self.scale is not None:
            return self.scale
        if self.dim is not None and self.alpha is not None:
            return self.alpha / self.dim
        return 1.0

    def apply_weight_decompose(self, updown, orig_weight):
        # Match the device/dtype
        orig_weight = orig_weight.to(updown.dtype)
        dora_scale = self.dora_scale.to(device=orig_weight.device, dtype=updown.dtype)
        updown = updown.to(orig_weight.device)

        merged_scale1 = updown + orig_weight

        # DoRA convention detection. Two flavors coexist in the wild:
        #
        # - per-input (DoRA paper / kohya): dora_scale stores per-column magnitudes,
        #   shape ``(1, in, ...)`` or ``(in,)``. ``W' = W * (m / ||W||_col)`` rescales
        #   each column to magnitude ``m[i]``.
        # - per-output (LyCORIS / PEFT / diffusers): dora_scale stores per-row
        #   magnitudes, shape ``(out, 1, ...)`` or ``(out,)``. ``W' = W * (m / ||W||_row)``
        #   rescales each row to magnitude ``m[o]``.
        #
        # PyTorch silently broadcasts ``(out, 1) / (1, in)`` into ``(out, in)``, so
        # mismatched conventions are not a shape error but a semantic one (the
        # update gets scrambled). Detection is structural rather than numeric:
        # a 2-D dora_scale with shape ``(out, 1, ...)`` is unambiguously per-output
        # even when ``out == in`` (square weights like self-attention q/k/v).
        # 1-D dora_scale falls back to comparing the length against out / in;
        # when both match (square weight), default to per-input for legacy compat.
        out_dim = merged_scale1.shape[0]
        in_dim = merged_scale1.shape[1] if merged_scale1.ndim >= 2 else None
        per_output = False
        if dora_scale.ndim >= 2:
            # ND form: leading dim equals out_dim and every trailing dim is 1.
            if dora_scale.shape[0] == out_dim and all(d == 1 for d in dora_scale.shape[1:]):
                per_output = True
        elif dora_scale.ndim == 1:
            # 1D vector: per-output only when length unambiguously matches out_dim.
            if dora_scale.shape[0] == out_dim and dora_scale.shape[0] != in_dim:
                per_output = True

        if per_output:
            # Per-output: norm along all non-output axes; result broadcasts as (out, 1, ...).
            merged_scale1_norm = (
                merged_scale1.reshape(out_dim, -1)
                .norm(dim=1, keepdim=True)
                .reshape(out_dim, *[1] * self.dora_norm_dims)
            )
        else:
            # Per-input: norm along all non-input axes; result broadcasts as (1, in, ...).
            norms = column_norms(merged_scale1) if self.dora_group is None else self.dora_group.column_norms(self, merged_scale1)
            merged_scale1_norm = norms.reshape(in_dim, *[1] * self.dora_norm_dims).transpose(0, 1)
            if dora_scale.ndim == merged_scale1_norm.ndim and dora_scale.shape[1] < in_dim: # widened input: added columns take their own norm and stay unchanged
                dora_scale = torch.cat([dora_scale, merged_scale1_norm[:, dora_scale.shape[1]:]], dim=1)

        dora_merged = merged_scale1 * (dora_scale / merged_scale1_norm)
        final_updown = dora_merged - orig_weight
        return final_updown

    def finalize_updown(self, updown, orig_weight, output_shape, ex_bias=None):
        if self.bias is not None:
            updown = updown.reshape(self.bias.shape)
            updown += self.bias.to(orig_weight.device, dtype=orig_weight.dtype)
            updown = updown.reshape(output_shape)
        if len(output_shape) == 4:
            updown = updown.reshape(output_shape)
        if orig_weight.size().numel() == updown.size().numel():
            updown = updown.reshape(orig_weight.shape)
        if ex_bias is not None:
            ex_bias = ex_bias * self.multiplier()
        updown = updown * self.calc_scale()
        if not self.decompose:
            return updown, ex_bias
        if self.dora_scale is not None:
            # LyCORIS/ComfyUI convention: alpha/rank is baked into the diff
            # before the decompose norm. The multiplier then lerps the full
            # merged delta (ComfyUI semantics: 0 disables, 1 equals the
            # trainer's output; LyCORIS weight-mode ratio interpolation is
            # not used since it leaves the diff applied at multiplier 0).
            updown = self.apply_weight_decompose(updown, orig_weight)
        return updown * self.multiplier(), ex_bias

    def calc_updown(self, target):
        raise NotImplementedError

    def forward(self, x, y):
        raise NotImplementedError
