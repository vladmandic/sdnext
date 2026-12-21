import os

from types import MappingProxyType
from hashlib import sha256

from openvino.frontend.pytorch.torchdynamo.partition import Partitioner # pylint: disable=no-name-in-module
from openvino.frontend.pytorch.fx_decoder import TorchFXPythonDecoder # pylint: disable=no-name-in-module
from openvino.frontend import FrontEndManager # pylint: disable=no-name-in-module
from openvino import Core, Type, PartialShape, serialize  # pylint: disable=no-name-in-module, import-self
from openvino.properties import hint as ov_hints  # pylint: disable=no-name-in-module

import torch
from torch._dynamo.backends.common import fake_tensor_unsupported
from torch._dynamo.backends.registry import register_backend
from torch._dynamo.source import (
    is_from_unspecialized_nn_module_source,
    is_from_unspecialized_param_buffer_source,
)

from torch._subclasses.fake_tensor import FakeTensor
from torch.fx.experimental.proxy_tensor import make_fx
from torch.fx import GraphModule
from torch.utils._pytree import tree_flatten

from modules import shared, devices
from modules.logger import log


def return_true(*args, **kwargs):
    return True

# Set default params
subgraph_type = []
torch._dynamo.config.cache_size_limit = max(64, torch._dynamo.config.cache_size_limit) # pylint: disable=protected-access
torch._dynamo.eval_frame.check_if_dynamo_supported = return_true # pylint: disable=protected-access
if hasattr(torch._dynamo.config, "inline_inbuilt_nn_modules"): # pylint: disable=protected-access
    torch._dynamo.config.inline_inbuilt_nn_modules = False # pylint: disable=protected-access
if hasattr(torch._dynamo.config, "use_recursive_dict_tags_for_guards"): # pylint: disable=protected-access
    torch._dynamo.config.use_recursive_dict_tags_for_guards = True # pylint: disable=protected-access


DEFAULT_OPENVINO_PYTHON_CONFIG = MappingProxyType(
    {
        "use_python_fusion_cache": True,
        "allow_single_op_fusion": True,
    },
)

dtype_mapping = {
        torch.float32: Type.f32,
        torch.float64: Type.f64,
        torch.float16: Type.f16,
        torch.bfloat16: Type.bf16,
        torch.float8_e4m3fn: Type.f8e4m3,
        torch.float8_e5m2: Type.f8e5m2,
        torch.int64: Type.i64,
        torch.uint64: Type.u64,
        torch.int32: Type.i32,
        torch.uint32: Type.u32,
        torch.int8: Type.i8,
        torch.uint8: Type.u8,
        torch.bool: Type.boolean
    }
if hasattr(torch, "float8_e8m0fnu"):
    dtype_mapping[torch.float8_e8m0fnu] = Type.f8e8m0


warned = False
def warn_once(msg):
    global warned # pylint: disable=global-statement
    if not warned:
        log.warning(msg)
        warned = True

class OpenVINOGraphModule(torch.nn.Module):
    def __init__(self, gm, partition_id, use_python_fusion_cache, model_hash_str: str | None = None, file_name="", int_inputs: list | None = None):
        if int_inputs is None:
            int_inputs = []
        super().__init__()
        self.gm = gm
        self.int_inputs = int_inputs
        self.partition_id = partition_id
        self.executor_parameters = {"use_python_fusion_cache": use_python_fusion_cache, "model_hash_str": model_hash_str}
        self.file_name = file_name

    def __call__(self, *args):
        ov_inputs = []
        for arg in args:
            if not isinstance(arg, int):
                ov_inputs.append(arg)
        for idx, int_input in self.int_inputs:
            ov_inputs.insert(idx, int_input)
        result = openvino_execute(self.gm, *ov_inputs, executor_parameters=self.executor_parameters, partition_id=self.partition_id, file_name=self.file_name)
        return result


def get_device_list():
    core = Core()
    available_devices = core.available_devices
    available_devices.sort(key=lambda d: (0 if "NPU" in d else 1 if "GPU" in d else 2, d)) # priority order: NPU > GPU > CPU
    return available_devices


def get_device(opts=None):
    if opts is None:
        opts = shared.opts
    if len(opts.openvino_devices) == 1:
        return opts.openvino_devices[0]
    elif len(opts.openvino_devices) > 1:
        active_device = []
        for hetero_device in get_device_list():
            if hetero_device in opts.openvino_devices:
                active_device.append(hetero_device)
        device = f"HETERO:{','.join(active_device)}" if len(active_device) > 0 else "AUTO"
    else: # len(opts.openvino_devices) == 0
        device = "AUTO"
    return device


def get_openvino_device(device=None):
    core = Core()
    try:
        return core.get_property(device or get_device(), "FULL_DEVICE_NAME")
    except Exception:
        return f"OpenVINO {get_device()}"


def get_openvino_capabilities(device=None):
    core = Core()
    try:
        capabilities = core.get_property(device or get_device(), "OPTIMIZATION_CAPABILITIES")
        return capabilities if isinstance(capabilities, list) else []
    except Exception:
        return []


def test_openvino_fp16(opts): # pylint: disable=unused-argument
    try:
        if "FP16" not in get_openvino_capabilities(device="CPU"):
            # Compile process and the rest of the non-compiled pipeline runs on the CPU regardless of the OpenVINO device
            return False
        device = get_device(opts=opts)
        if device.startswith("HETERO:"):
            for hetero_device in device.removeprefix("HETERO:").split(","):
                if "FP16" not in get_openvino_capabilities(device=hetero_device):
                    return False
            return True
        return "FP16" in get_openvino_capabilities(device=device)
    except Exception:
        return False


def test_openvino_bf16(opts): # pylint: disable=unused-argument
    # Every OpenVINO device fails with BF16
    return False


def cached_model_name(model_hash_str, device, args, cache_root, reversed = False): # pylint: disable=redefined-builtin
    if model_hash_str is None:
        return None

    model_cache_dir = cache_root + "/model/"

    try:
        os.makedirs(model_cache_dir, exist_ok=True)
        file_name = model_cache_dir + model_hash_str + "_" + device
    except OSError as error:
        log.error(f"Cache directory {cache_root} cannot be created. Model caching is disabled. Error: {error}")
        return None

    inputs_str = ""
    for input_data in args:
        if isinstance(input_data, torch.SymInt):
            if reversed:
                inputs_str = "_" + "torch.SymInt[]" + inputs_str
            else:
                inputs_str += "_" + "torch.SymInt[]"
        elif isinstance(input_data, int):
            pass
        else:
            if reversed:
                inputs_str = "_" + str(input_data.type()) + str(input_data.size())[11:-1].replace(" ", "") + inputs_str
            else:
                inputs_str += "_" + str(input_data.type()) + str(input_data.size())[11:-1].replace(" ", "")
    inputs_str = sha256(inputs_str.encode('utf-8')).hexdigest()
    file_name += "_" + inputs_str

    return file_name


def execute(
    gm,
    *args,
    executor = "openvino",
    executor_parameters = None,
    file_name = ""
):
    if executor == "openvino":
        return openvino_execute_partitioned(gm, *args, executor_parameters=executor_parameters, file_name=file_name)
    elif executor == "strictly_openvino":
        return openvino_execute(gm, *args, executor_parameters=executor_parameters, file_name=file_name)

    msg = f"Received unexpected value for 'executor': {executor}. Allowed values are: openvino, strictly_openvino."
    raise ValueError(msg)


def execute_cached(compiled_model, *args):
    flat_args, _ = tree_flatten(args)
    ov_inputs = [a.detach().cpu().numpy() for a in flat_args]

    if shared.compiled_model_state.cn_model == []:
        ov_inputs.reverse()

    res = compiled_model(ov_inputs)
    result = [torch.from_numpy(res[out]) for out in compiled_model.outputs]
    return result

def openvino_compile(gm: GraphModule, *example_inputs, model_hash_str: str | None = None, file_name=""):
    core = Core()
    device = get_device()

    if file_name is not None and os.path.isfile(file_name + ".xml") and os.path.isfile(file_name + ".bin"):
        om = core.read_model(file_name + ".xml")
    else:
        fe_manager = FrontEndManager()
        fe = fe_manager.load_by_framework("pytorch")

        input_shapes = []
        input_types = []
        for input_data in example_inputs:
            if isinstance(input_data, torch.SymInt):
                input_types.append(torch.SymInt)
                input_shapes.append(torch.Size([]))
            elif isinstance(input_data, int):
                pass
            else:
                input_types.append(input_data.type())
                input_shapes.append(input_data.size())

        decoder = TorchFXPythonDecoder(gm, input_shapes=input_shapes, input_types=input_types)
        im = fe.load(decoder)
        om = fe.convert(im)

        if file_name is not None:
            serialize(om, file_name + ".xml", file_name + ".bin")
            if shared.compiled_model_state.cn_model != []:
                f = open(file_name + ".txt", "w", encoding="utf-8")
                for input_data in example_inputs:
                    f.write(str(input_data.size()))
                    f.write("\n")
                f.close()

    idx_minus = 0
    for idx, input_data in enumerate(example_inputs):
        if isinstance(input_data, int):
            idx_minus += 1
        else:
            om.inputs[idx-idx_minus].get_node().set_element_type(dtype_mapping[input_data.dtype])
            om.inputs[idx-idx_minus].get_node().set_partial_shape(PartialShape(list(input_data.shape)))
    om.validate_nodes_and_infer_types()

    hints = {}
    if shared.opts.openvino_accuracy == "performance":
        hints[ov_hints.execution_mode] = ov_hints.ExecutionMode.PERFORMANCE # pylint: disable=c-extension-no-member
    elif shared.opts.openvino_accuracy == "accuracy":
        hints[ov_hints.execution_mode] = ov_hints.ExecutionMode.ACCURACY # pylint: disable=c-extension-no-member
    if model_hash_str is not None:
        hints['CACHE_DIR'] = shared.opts.openvino_cache_path + '/blob'
    core.set_property(hints)

    log.debug(f'OpenVINO compile cache: device={device} backend={shared.opts.cuda_compile_backend} accuracy={shared.opts.openvino_accuracy} hints={hints} hash={model_hash_str} file="{file_name}"')
    compiled_model = core.compile_model(om, device)
    return compiled_model


def openvino_compile_cached_model(cached_model_path, *example_inputs):
    core = Core()
    om = core.read_model(cached_model_path + ".xml")

    for idx, input_data in enumerate(example_inputs):
        om.inputs[idx].get_node().set_element_type(dtype_mapping[input_data.dtype])
        om.inputs[idx].get_node().set_partial_shape(PartialShape(list(input_data.shape)))
    om.validate_nodes_and_infer_types()

    hints = {'CACHE_DIR': shared.opts.openvino_cache_path + '/blob'}
    if shared.opts.openvino_accuracy == "performance":
        hints[ov_hints.execution_mode] = ov_hints.ExecutionMode.PERFORMANCE # pylint: disable=c-extension-no-member
    elif shared.opts.openvino_accuracy == "accuracy":
        hints[ov_hints.execution_mode] = ov_hints.ExecutionMode.ACCURACY # pylint: disable=c-extension-no-member
    core.set_property(hints)

    device = get_device()
    log.debug(f'OpenVINO compile: device={device} hints={hints} cached="{cached_model_path}"')
    compiled_model = core.compile_model(om, device)
    return compiled_model


def openvino_execute(gm: GraphModule, *args, executor_parameters=None, partition_id=None, file_name=""):
    if hasattr(gm, "partition_id"):
        partition_id = gm.partition_id
    if hasattr(gm, "gm"):
        gm = gm.gm
    executor_parameters = executor_parameters or DEFAULT_OPENVINO_PYTHON_CONFIG

    use_cache = partition_id is not None and executor_parameters.get(
        "use_python_fusion_cache",
        DEFAULT_OPENVINO_PYTHON_CONFIG["use_python_fusion_cache"],
    )

    model_hash_str = executor_parameters.get("model_hash_str", None)
    if model_hash_str is not None:
        model_hash_str = model_hash_str + str(partition_id) if partition_id is not None else ""

    if use_cache and (partition_id in shared.compiled_model_state.compiled_cache.keys()):
        compiled = shared.compiled_model_state.compiled_cache[partition_id]
        req = shared.compiled_model_state.req_cache[partition_id]
    else:
        if (shared.compiled_model_state.cn_model != [] and file_name is not None
                and os.path.isfile(file_name + ".xml") and os.path.isfile(file_name + ".bin")):
            compiled = openvino_compile_cached_model(file_name, *args)
        else:
            compiled = openvino_compile(gm, *args, model_hash_str=model_hash_str, file_name=file_name)
        if use_cache:
            shared.compiled_model_state.compiled_cache[partition_id] = compiled
        req = compiled.create_infer_request()
        if use_cache:
            shared.compiled_model_state.req_cache[partition_id] = req

    flat_args, _ = tree_flatten(args)
    ov_inputs = []
    for arg in flat_args:
        if not isinstance(arg, int):
            ov_inputs.append(arg.detach().cpu().numpy())

    res = req.infer(ov_inputs, share_inputs=True, share_outputs=True)

    results1 = [torch.from_numpy(res[out]) for out in compiled.outputs]
    if len(results1) == 1:
        return results1[0]
    return results1


def openvino_execute_partitioned(gm: GraphModule, *args, executor_parameters=None, file_name=""):
    executor_parameters = executor_parameters or DEFAULT_OPENVINO_PYTHON_CONFIG

    use_python_fusion_cache = executor_parameters.get(
        "use_python_fusion_cache",
        DEFAULT_OPENVINO_PYTHON_CONFIG["use_python_fusion_cache"],
    )
    model_hash_str = executor_parameters.get("model_hash_str", None)

    if file_name:
        signature = file_name.rsplit("/", maxsplit=1)[-1].split("_fs", maxsplit=1)[0]
    else:
        signature = "signature"
    if model_hash_str is None:
        file_name = None

    idx_minus = 0
    int_inputs = []
    for idx, input_data in enumerate(args):
        if isinstance(input_data, int):
            int_inputs.append([idx, input_data])
            idx_minus += 1
        elif isinstance(input_data, torch.Tensor):
            signature = signature + "_" + str(idx-idx_minus) + ":" + str(input_data.type())[6:] + ":" + str(input_data.size())[11:-1].replace(" ", "")
        else:
            signature = signature + "_" + str(idx-idx_minus) + ":" + type(input_data).__name__ + ":val(" + str(input_data) + ")"

    if signature not in shared.compiled_model_state.partitioned_modules:
        shared.compiled_model_state.partitioned_modules[signature] = partition_graph(
            gm,
            use_python_fusion_cache=use_python_fusion_cache,
            model_hash_str=model_hash_str,
            file_name=file_name,
            int_inputs=int_inputs,
        )

    ov_inputs = []
    for arg in args:
        if not isinstance(arg, int):
            ov_inputs.append(arg)
    for idx, int_input in shared.compiled_model_state.partitioned_modules[signature][1]:
        ov_inputs.insert(idx, int_input)
    return shared.compiled_model_state.partitioned_modules[signature][0](*ov_inputs)


def partition_graph(gm: GraphModule, use_python_fusion_cache: bool, model_hash_str: str | None = None, file_name="", int_inputs=None):
    if int_inputs is None:
        int_inputs = []
    for node in gm.graph.nodes:
        if node.op == "call_module" and "fused_" in node.name:
            openvino_submodule = getattr(gm, node.name)
            if isinstance(openvino_submodule, OpenVINOGraphModule):
                int_inputs = openvino_submodule.int_inputs
                continue
            gm.delete_submodule(node.target)
            gm.add_submodule(
                node.target,
                OpenVINOGraphModule(
                    openvino_submodule, shared.compiled_model_state.partition_id, use_python_fusion_cache,
                    model_hash_str=model_hash_str, file_name=file_name, int_inputs=int_inputs),
            )
            shared.compiled_model_state.partition_id += 1

    return gm, int_inputs


def generate_subgraph_str(tensor):
    if hasattr(tensor, "weight"):
        shared.compiled_model_state.model_hash_str = shared.compiled_model_state.model_hash_str + sha256(str(tensor.weight).encode('utf-8')).hexdigest()
    return tensor


def get_subgraph_type(tensor):
    subgraph_type.append(type(tensor))
    return tensor


def _materialize_fake_input(x):
    if isinstance(x, FakeTensor):
        shape = [int(s.node.shape_env.size_hint(s.node.expr) or 1) if isinstance(s, torch.SymInt) else int(s) for s in x.size()]
        stride = [int(s.node.shape_env.size_hint(s.node.expr) or 1) if isinstance(s, torch.SymInt) else int(s) for s in x.stride()]
        return torch.empty_strided(shape, stride, dtype=x.dtype, device=x.device)
    return x


def _extract_lifted_params(subgraph: GraphModule, example_inputs):
    placeholders = [n for n in subgraph.graph.nodes if n.op == "placeholder"]
    if len(placeholders) != len(example_inputs):
        return {}, list(range(len(example_inputs))), [_materialize_fake_input(x) for x in example_inputs]

    frozen_tensors = {}
    preserved_indices = []
    activation_inputs = []

    for idx, (node, inp) in enumerate(zip(placeholders, example_inputs)):
        grapharg = node.meta.get("grapharg")
        real_tensor = None
        if grapharg is not None and getattr(grapharg, "is_tensor", True):
            src = getattr(grapharg, "source", None)
            candidate = grapharg.example
            if isinstance(candidate, torch.Tensor) and (
                isinstance(candidate, torch.nn.Parameter)
                or (
                    src is not None
                    and (
                        is_from_unspecialized_param_buffer_source(src)
                        or is_from_unspecialized_nn_module_source(src)
                    )
                )
            ):
                real_tensor = candidate

        if real_tensor is not None:
            frozen_tensors[idx] = real_tensor
        else:
            preserved_indices.append(idx)
            activation_inputs.append(_materialize_fake_input(inp))

    return frozen_tensors, preserved_indices, activation_inputs


def openvino_fx(subgraph, example_inputs, options=None): # pylint: disable=unused-argument
    dont_use_faketensors = False
    executor_parameters = None
    inputs_reversed = False
    maybe_fs_cached_name = None

    frozen_tensors, preserved_indices, activation_inputs = _extract_lifted_params(subgraph, example_inputs)
    total_inputs = len(example_inputs)

    subgraph_type.clear()
    subgraph.apply(get_subgraph_type)

    # SD 1.5 / SDXL Text Encoder (torch<=2.11 fallback)
    if (
        len(subgraph_type) >= 4 and
        subgraph_type[0] is torch.nn.modules.sparse.Embedding and
        subgraph_type[1] is torch.nn.modules.sparse.Embedding and
        subgraph_type[2] is torch.nn.modules.normalization.LayerNorm and
        subgraph_type[3] is torch.nn.modules.linear.Linear
    ):
        dont_use_faketensors = True

    # Create a hash to be used for caching
    shared.compiled_model_state.model_hash_str = ""
    if frozen_tensors:
        for idx in sorted(frozen_tensors):
            shared.compiled_model_state.model_hash_str += sha256(str(frozen_tensors[idx]).encode("utf-8")).hexdigest()
    else:
        subgraph.apply(generate_subgraph_str)
    shared.compiled_model_state.model_hash_str = sha256(shared.compiled_model_state.model_hash_str.encode("utf-8")).hexdigest()

    # Use only non-frozen runtime inputs from here on
    example_inputs = activation_inputs

    # Check if the model was fully supported and already cached
    example_inputs.reverse()
    inputs_reversed = True
    maybe_fs_cached_name = cached_model_name(shared.compiled_model_state.model_hash_str + "_fs", get_device(), example_inputs, shared.opts.openvino_cache_path)
    if not shared.opts.openvino_disable_model_caching:
        os.environ.setdefault('OPENVINO_TORCH_MODEL_CACHING', "1")
        executor_parameters = {"model_hash_str": shared.compiled_model_state.model_hash_str}

        if os.path.isfile(maybe_fs_cached_name + ".xml") and os.path.isfile(maybe_fs_cached_name + ".bin"):
            example_inputs_reordered = []
            if os.path.isfile(maybe_fs_cached_name + ".txt"):
                with open(maybe_fs_cached_name + ".txt", "r", encoding="utf-8") as f:
                    for input_data in example_inputs:
                        shape = f.readline()
                        if str(input_data.size()) != shape:
                            for idx1, input_data1 in enumerate(example_inputs):
                                if str(input_data1.size()).strip() == str(shape).strip():
                                    example_inputs_reordered.append(example_inputs[idx1])
                example_inputs = example_inputs_reordered

            if dont_use_faketensors or shared.opts.openvino_disable_memory_cleanup:
                pass
            else:
                from modules.sd_models_utils import convert_to_faketensors
                subgraph = subgraph.apply(convert_to_faketensors)
                devices.torch_gc(force=True, reason='openvino')

            compiled_model = openvino_compile_cached_model(maybe_fs_cached_name, *example_inputs)

            def _call(*args):
                runtime_args = [args[i] for i in preserved_indices]
                if (shared.compiled_model_state.cn_model != [] and str(shared.compiled_model_state.cn_model) in maybe_fs_cached_name):
                    args_reordered = []
                    if os.path.isfile(maybe_fs_cached_name + ".txt"):
                        with open(maybe_fs_cached_name + ".txt", "r", encoding="utf-8") as f:
                            for input_data in runtime_args:
                                shape = f.readline()
                                if str(input_data.size()) != shape:
                                    for idx1, input_data1 in enumerate(runtime_args):
                                        if str(input_data1.size()).strip() == str(shape).strip():
                                            args_reordered.append(runtime_args[idx1])
                        runtime_args = args_reordered

                res = execute_cached(compiled_model, *runtime_args)
                shared.compiled_model_state.partition_id = shared.compiled_model_state.partition_id + 1
                return res
            return _call
    else:
        os.environ.setdefault('OPENVINO_TORCH_MODEL_CACHING', "0")

    if inputs_reversed:
        example_inputs.reverse()

    if frozen_tensors:
        def _frozen_forward(*runtime_args):
            full_args = [None] * total_inputs
            for idx, t in frozen_tensors.items():
                full_args[idx] = t.detach()
            for pos, orig_idx in enumerate(preserved_indices):
                full_args[orig_idx] = runtime_args[pos]
            return subgraph(*full_args)
        trace_target = _frozen_forward
    else:
        trace_target = subgraph

    model = make_fx(trace_target)(*example_inputs)
    for node in model.graph.nodes:
        if node.target == torch.ops.aten.mul_.Tensor:
            node.target = torch.ops.aten.mul.Tensor
        elif node.target == torch.ops.aten._unsafe_index.Tensor: # pylint: disable=protected-access
            node.target = torch.ops.aten.index.Tensor
    with devices.inference_context():
        model.eval()
    partitioner = Partitioner(options=None)
    compiled_model = partitioner.make_partitions(model, options=None)

    if executor_parameters is not None and 'model_hash_str' in executor_parameters:
        fully_supported = partitioner.check_fully_supported(compiled_model)
        if fully_supported:
            executor_parameters["model_hash_str"] += "_fs"

    def _call(*args):
        runtime_args = [args[i] for i in preserved_indices]
        res = execute(compiled_model, *runtime_args, executor="openvino", executor_parameters=executor_parameters, file_name=maybe_fs_cached_name)
        return res
    return _call


if "openvino_fx" not in torch.compiler.list_backends():
    register_backend(compiler_fn=openvino_fx, name="openvino_fx")
