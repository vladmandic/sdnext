import os
import sys
import torch
try:
    import intel_extension_for_pytorch as ipex # pylint: disable=import-error, unused-import
    has_ipex = True
except Exception:
    has_ipex = False
from .hijacks import ipex_hijacks

torch_version = torch.__version__[:4]
if torch_version[-1] not in {"0", "1", "2", "3", "4", "5", "6", "7", "8", "9"}:
    torch_version = torch_version[:-1]
torch_version = torch_version.split(".")
torch_version[0], torch_version[1] = int(torch_version[0]), int(torch_version[1])

# pylint: disable=protected-access, missing-function-docstring, line-too-long

def return_true(*args, **kwargs) -> bool:
    return True

def return_false(*args, **kwargs) -> bool:
    return False

def return_none(*args, **kwargs) -> None:
    return None

def return_zero(*args, **kwargs) -> int:
    return 0

def return_cuda_version(*args, **kwargs) -> tuple[int, int]:
    return (12,1)

def return_xpu_string(*args, **kwargs) -> str:
    return "xpu"

def return_arch_list(*args, **kwargs) -> list[str]:
    return ["pvc", "dg2", "ats-m150"]


def ipex_init(): # pylint: disable=too-many-statements
    try:
        if hasattr(torch, "cuda") and hasattr(torch.cuda, "is_xpu_hijacked") and torch.cuda.is_xpu_hijacked:
            return True, "Skipping IPEX hijack"
        else:
            try:
                # force xpu device on torch compile and triton
                # import inductor utils to get around lazy import
                from torch._inductor import utils as torch_inductor_utils # pylint: disable=import-error, unused-import # noqa: F401,RUF100
                torch._inductor.utils.GPU_TYPES = ["xpu"]
                torch._inductor.utils.get_gpu_type = return_xpu_string
                from triton import backends as triton_backends # pylint: disable=import-error
                for key, value in triton_backends.backends.items():
                    if key not in {"xpu", "intel"} and hasattr(value, "driver") and hasattr(value.driver, "is_active"):
                        value.driver.is_active = return_false
            except Exception:
                pass
            try:
                from torch._inductor.runtime import benchmarking as torch_inductor_benchmarking # pylint: disable=import-error, unused-import # noqa: F401,RUF100
                torch._inductor.runtime.benchmarking.get_default_gpu_device_type = return_xpu_string
                torch._inductor.runtime.benchmarking.GPU_BENCHMARK_DEVICE_TYPES = ("xpu",)
            except Exception:
                pass
            try:
                from torch._dynamo.device_interface import get_interface_for_device, register_interface_for_device
                register_interface_for_device("cuda", get_interface_for_device("xpu"))
            except Exception:
                pass
            # Replace cuda with xpu:
            torch.cuda.current_device = torch.xpu.current_device
            torch.cuda.device = torch.xpu.device
            torch.cuda.device_count = torch.xpu.device_count
            torch.cuda.device_of = torch.xpu.device_of
            torch.cuda.get_device_name = torch.xpu.get_device_name
            torch.cuda.init = torch.xpu.init
            torch.cuda.is_available = torch.xpu.is_available
            torch.cuda.is_initialized = torch.xpu.is_initialized
            torch.cuda.stream = torch.xpu.stream
            torch.cuda.Event = torch.xpu.Event
            torch.cuda.Stream = torch.xpu.Stream
            torch.cuda.streams = torch.xpu.streams
            torch.cuda.Any = torch.xpu.Any
            torch.cuda.default_generators = torch.xpu.default_generators
            torch.cuda.set_stream = torch.xpu.set_stream
            torch.cuda.torch = torch.xpu.torch
            torch.cuda.StreamContext = torch.xpu.StreamContext
            torch.cuda.random = torch.xpu.random
            torch.cuda._lazy_init = torch.xpu._lazy_init
            torch.cuda._lazy_call = torch.xpu._lazy_call
            torch.cuda.is_current_stream_capturing = return_false

            torch.cuda.__annotations__ = torch.xpu.__annotations__
            torch.cuda.__builtins__ = torch.xpu.__builtins__
            torch.cuda.__name__ = torch.xpu.__name__
            torch.cuda.__spec__ = torch.xpu.__spec__
            torch.cuda.__file__ = torch.xpu.__file__
            torch.cuda.__path__ = torch.xpu.__path__
            torch.cuda.__doc__ = torch.xpu.__doc__
            torch.cuda.__package__ = getattr(torch.xpu, "__package__", None)
            torch.cuda.__cached__ = getattr(torch.xpu, "__cached__", None)
            torch.cuda.__loader__ = getattr(torch.xpu, "__loader__", None)

            torch.Tensor.cuda = torch.Tensor.xpu
            torch.Tensor.is_cuda = torch.Tensor.is_xpu
            torch.nn.Module.cuda = torch.nn.Module.xpu

            if torch_version[0] < 2 or (torch_version[0] == 2 and torch_version[1] < 3):
                torch.cuda.threading = torch.xpu.lazy_init.threading
                torch.cuda.traceback = torch.xpu.lazy_init.traceback

                torch.cuda._initialization_lock = torch.xpu.lazy_init._initialization_lock
                torch.cuda._initialized = torch.xpu.lazy_init._initialized
                torch.cuda._is_in_bad_fork = torch.xpu.lazy_init._is_in_bad_fork
                torch.cuda._lazy_seed_tracker = torch.xpu.lazy_init._lazy_seed_tracker
                torch.cuda._queued_calls = torch.xpu.lazy_init._queued_calls
                torch.cuda._tls = torch.xpu.lazy_init._tls
                torch.cuda._lazy_new = torch.xpu._lazy_new

                torch.cuda.FloatTensor = torch.xpu.FloatTensor
                torch.cuda.FloatStorage = torch.xpu.FloatStorage
                torch.cuda.BFloat16Tensor = torch.xpu.BFloat16Tensor
                torch.cuda.BFloat16Storage = torch.xpu.BFloat16Storage
                torch.cuda.HalfTensor = torch.xpu.HalfTensor
                torch.cuda.HalfStorage = torch.xpu.HalfStorage
                torch.cuda.ByteTensor = torch.xpu.ByteTensor
                torch.cuda.ByteStorage = torch.xpu.ByteStorage
                torch.cuda.DoubleTensor = torch.xpu.DoubleTensor
                torch.cuda.DoubleStorage = torch.xpu.DoubleStorage
                torch.cuda.ShortTensor = torch.xpu.ShortTensor
                torch.cuda.ShortStorage = torch.xpu.ShortStorage
                torch.cuda.LongTensor = torch.xpu.LongTensor
                torch.cuda.LongStorage = torch.xpu.LongStorage
                torch.cuda.IntTensor = torch.xpu.IntTensor
                torch.cuda.IntStorage = torch.xpu.IntStorage
                torch.cuda.CharTensor = torch.xpu.CharTensor
                torch.cuda.CharStorage = torch.xpu.CharStorage
                torch.cuda.BoolTensor = torch.xpu.BoolTensor
                torch.cuda.BoolStorage = torch.xpu.BoolStorage
                torch.cuda.ComplexFloatStorage = torch.xpu.ComplexFloatStorage
                torch.cuda.ComplexDoubleStorage = torch.xpu.ComplexDoubleStorage
                if has_ipex:
                    torch._C._cuda_getCurrentRawStream = ipex._C._getCurrentRawStream
            else:
                torch.cuda.threading = torch.xpu.threading
                torch.cuda.traceback = torch.xpu.traceback

                torch.cuda._initialization_lock = torch.xpu._initialization_lock
                torch.cuda._initialized = torch.xpu._initialized
                torch.cuda._is_in_bad_fork = torch.xpu._is_in_bad_fork
                torch.cuda._lazy_seed_tracker = torch.xpu._lazy_seed_tracker
                torch.cuda._queued_calls = torch.xpu._queued_calls
                torch.cuda._tls = torch.xpu._tls

                torch._C._cuda_getCurrentRawStream = torch._C._xpu_getCurrentRawStream

            if torch_version[0] < 2 or (torch_version[0] == 2 and torch_version[1] < 5):
                torch.cuda.os = torch.xpu.os
                torch.cuda.Device = torch.xpu.Device
                torch.cuda.warnings = torch.xpu.warnings
                torch.cuda.classproperty = torch.xpu.classproperty
                torch.UntypedStorage.cuda = torch.UntypedStorage.xpu

            if torch_version[0] < 2 or (torch_version[0] == 2 and torch_version[1] < 7):
                torch.cuda.Tuple = torch.xpu.Tuple
                torch.cuda.List = torch.xpu.List

            if torch_version[0] < 2 or (torch_version[0] == 2 and torch_version[1] < 8):
                if has_ipex:
                    torch.cuda.memory_summary = torch.xpu.memory_summary
                    torch.cuda.memory_snapshot = torch.xpu.memory_snapshot

            if torch_version[0] < 2 or (torch_version[0] == 2 and torch_version[1] < 11):
                torch.cuda.Union = torch.xpu.Union
                torch.cuda._device = torch.xpu._device
                torch.cuda._device_t = torch.xpu._device_t

            if torch_version[0] < 2 or (torch_version[0] == 2 and torch_version[1] < 12):
                torch.cuda.Optional = torch.xpu.Optional

            # Memory:
            if "linux" in sys.platform and "WSL2" in os.popen("uname -a").read():
                torch.xpu.empty_cache = return_none
            torch.cuda.empty_cache = torch.xpu.empty_cache

            if torch_version[0] >= 2 and torch_version[1] >= 8:
                old_cpa = torch.cuda.memory.CUDAPluggableAllocator
                torch.cuda.memory = torch.xpu.memory
                torch.xpu.memory.CUDAPluggableAllocator = old_cpa
            else:
                torch.cuda.memory = torch.xpu.memory

            torch.cuda.memory_stats = torch.xpu.memory_stats
            torch.cuda.memory_allocated = torch.xpu.memory_allocated
            torch.cuda.max_memory_allocated = torch.xpu.max_memory_allocated
            torch.cuda.memory_reserved = torch.xpu.memory_reserved
            torch.cuda.memory_cached = torch.xpu.memory_reserved
            torch.cuda.max_memory_reserved = torch.xpu.max_memory_reserved
            torch.cuda.max_memory_cached = torch.xpu.max_memory_reserved
            torch.cuda.reset_peak_memory_stats = torch.xpu.reset_peak_memory_stats
            torch.cuda.reset_max_memory_cached = torch.xpu.reset_peak_memory_stats
            torch.cuda.reset_max_memory_allocated = torch.xpu.reset_peak_memory_stats
            torch.cuda.memory_stats_as_nested_dict = torch.xpu.memory_stats_as_nested_dict
            torch.cuda.reset_accumulated_memory_stats = torch.xpu.reset_accumulated_memory_stats

            # RNG:
            torch.cuda.get_rng_state = torch.xpu.get_rng_state
            torch.cuda.get_rng_state_all = torch.xpu.get_rng_state_all
            torch.cuda.set_rng_state = torch.xpu.set_rng_state
            torch.cuda.set_rng_state_all = torch.xpu.set_rng_state_all
            torch.cuda.manual_seed = torch.xpu.manual_seed
            torch.cuda.manual_seed_all = torch.xpu.manual_seed_all
            torch.cuda.seed = torch.xpu.seed
            torch.cuda.seed_all = torch.xpu.seed_all
            torch.cuda.initial_seed = torch.xpu.initial_seed

            # Fix functions with ipex:
            torch.has_cuda = True
            torch.version.cuda = "12.1"
            torch.backends.cuda.is_built = return_false
            torch._utils._get_available_device_type = return_xpu_string

            # torch.xpu.mem_get_info always returns the total memory as free memory
            def mem_get_info(device=None):
                return [(torch.xpu.get_device_properties(device).total_memory - torch.xpu.memory_reserved(device)), torch.xpu.get_device_properties(device).total_memory]
            torch.xpu.mem_get_info = mem_get_info
            torch.cuda.mem_get_info = torch.xpu.mem_get_info

            torch.cuda.has_half = True
            torch.cuda.is_bf16_supported = getattr(torch.xpu, "is_bf16_supported", return_true)
            torch.cuda.is_fp16_supported = getattr(torch.xpu, "is_fp16_supported", return_true)
            torch.cuda.get_arch_list = getattr(torch.xpu, "get_arch_list", return_arch_list)
            torch.cuda.get_device_capability = return_cuda_version
            torch.cuda.ipc_collect = return_none
            torch.cuda.utilization = return_zero

            device_supports_fp64 = ipex_hijacks()
            try:
                from .diffusers import ipex_diffusers
                ipex_diffusers(device_supports_fp64=device_supports_fp64)
            except Exception: # pylint: disable=broad-exception-caught
                pass
            torch.cuda.is_xpu_hijacked = True
    except Exception as e:
        return False, e
    return True, None
