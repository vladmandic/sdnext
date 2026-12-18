import base64
import os
import io
import time
from collections.abc import Callable
from contextvars import ContextVar
from threading import Lock, Thread
from typing import Any
from pydantic import BaseModel, Field # pylint: disable=no-name-in-module
from modules import shared
from modules.logger import log


task_id = None
task_start = 0
task_end = 0
task_name = None
task_idle_offload = True
task_idle_unload = True
pending_tasks = {}
finished_tasks = []
recorded_results = []
recorded_results_limit = 2
_active_chat_operations = 0
_chat_operations_lock = Lock()
_task_state_lock = Lock()
_active_progress_task: ContextVar[str | None] = ContextVar('active_progress_task', default=None)
debug = os.environ.get('SD_STATE_DEBUG', None) is not None
debug_log = log.trace if debug else lambda *args, **kwargs: None


def start_chat_operation():
    global _active_chat_operations # pylint: disable=global-statement
    with _chat_operations_lock:
        _active_chat_operations += 1


def finish_chat_operation():
    global _active_chat_operations # pylint: disable=global-statement
    with _chat_operations_lock:
        _active_chat_operations = max(0, _active_chat_operations - 1)


def is_chat_operation_active():
    with _chat_operations_lock:
        return _active_chat_operations > 0


def start_task(id_task, job_name=None):
    global task_id, task_start, task_name, task_end # pylint: disable=global-statement
    with _task_state_lock:
        if task_id != id_task:
            task_id = id_task
            task_name = job_name
            task_start = time.time()
            task_end = 0
            log.debug(f'Task: start id={task_id} name="{task_name}" pending={len(pending_tasks)} finished={len(finished_tasks)}')
            pending_tasks.pop(task_id, None)


def record_results(id_task, res):
    recorded_results.append((id_task, res))
    if len(recorded_results) > recorded_results_limit:
        recorded_results.pop(0)


def finish_task(id_task):
    global task_id, task_start, task_end, task_idle_offload, task_idle_unload # pylint: disable=global-statement
    with _task_state_lock:
        if task_id == id_task:
            task_end = time.time()
            task_duration = task_end - task_start
            task_start = 0
            log.debug(f'Task: end id={task_id} name="{task_name}" time={task_duration:.2f}')
            task_id = None
            task_idle_offload = False
            task_idle_unload = False
        if id_task not in finished_tasks:
            finished_tasks.append(id_task)
        if len(finished_tasks) > 1024*1024:
            finished_tasks.pop(0)


def run_tracked_task(id_task: str, job_name: str, func: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Run a synchronous long operation with one balanced progress-task lifecycle."""
    active_task = _active_progress_task.get()
    if active_task is not None:
        log.warning(f'Progress: task={id_task} parent={active_task} nested call detected')
        return func(*args, **kwargs)

    token = _active_progress_task.set(id_task)
    try:
        start_task(id_task, job_name=job_name)
        try:
            result = func(*args, **kwargs)
        except Exception:
            finish_task(id_task)
            raise
        finish_task(id_task)
        return result
    finally:
        _active_progress_task.reset(token)


def add_task_to_queue(id_job):
    pending_tasks[id_job] = time.time()


def get_tasks():
    return {
        "current": task_id,
        "pending": list(pending_tasks.keys()),
        "finished": finished_tasks,
        "results": recorded_results,
    }


def check_idle():
    global task_idle_offload, task_idle_unload # pylint: disable=global-statement
    if (task_id is not None) or (task_end == 0): # busy
        return
    idle = time.time() - task_end
    if not task_idle_offload and idle > shared.opts.offload_timeout > 0:
        with _task_state_lock:
            log.info(f'Idle: offload timeout={idle:.2f} method={shared.opts.diffusers_offload_mode}')
            try:
                if shared.sd_loaded:
                    from modules.sd_offload import offload_all
                    offload_all(shared.sd_model, reason='idle')
                from modules.sd_offload_aux import offload_aux_all
                offload_aux_all()
            except Exception as e:
                log.error(f'Idle: offload failed: {e}')
            else:
                task_idle_offload = True
    if not task_idle_unload and idle > shared.opts.unload_timeout > 0:
        with _task_state_lock:
            log.info(f'Idle: unload timeout={idle:.2f}')
            if shared.sd_loaded:
                from modules.sd_models import unload_model_weights
                unload_model_weights()
            from modules.processing_vae import vae_preview_unload
            vae_preview_unload()
            from modules.sd_offload_aux import unload_aux_all
            unload_aux_all()
            from modules.upscaler import unload_upscalers
            unload_upscalers()
            task_idle_unload = True


def check_idle_thread():
    while True:
        time.sleep(1)
        check_idle()


class ProgressRequest(BaseModel):
    id_task: str = Field(default=None, title="Task ID", description="id of the task to get progress for")
    id_live_preview: int = Field(default=-1, title="Live preview image ID", description="id of last received last preview image")


class InternalProgressResponse(BaseModel):
    job: str = Field(default=None, title="Job name", description="Internal job name")
    job_timestamp: str|None = Field(default=None, title="Job timestamp", description="Timestamp of the job start")
    job_time: float|None = Field(default=None, title="Job start time", description="Time of the job start")
    textinfo: str|None = Field(default=None, title="Info text", description="Info text used by WebUI.")
    # status fields
    active: bool = Field(title="Whether the task is being worked on right now", default=False)
    queued: bool = Field(title="Whether the task is in queue", default=False)
    paused: bool = Field(title="Whether the task is paused", default=False)
    completed: bool = Field(title="Whether the task has already finished", default=False)
    skipped: bool = Field(title="Whether the task was skipped", default=False)
    interrupted: bool = Field(title="Whether the task was interrupted", default=False)
    debug: bool = Field(title="Debug logging level", default=False)
    # raw fields
    step: int = Field(default=None, title="Current step", description="Current step of the task")
    steps: int = Field(default=None, title="Total steps", description="Total number of steps")
    batch_no: int = Field(default=None, title="Current batch", description="Current batch")
    batch_count: int = Field(default=None, title="Total batches", description="Total number of batches")
    # calculated fields
    progress: float = Field(default=None, title="Progress", description="The progress with a range of 0 to 1")
    eta: float|None = Field(default=None, title="ETA in secs")
    # image fields
    live_preview: str|None = Field(default=None, title="Live preview image", description="Current live preview; a data: uri")
    id_live_preview: int|None = Field(default=-1, title="Live preview image ID", description="Send this together with next request to prevent receiving same image")


def api_progress(req: ProgressRequest):
    active = (req.id_task == task_id) or (req.id_task == 'undefined' and is_chat_operation_active())
    queued = req.id_task in pending_tasks
    completed = req.id_task in finished_tasks
    step = max(shared.state.sampling_step, 0)
    steps = max(shared.state.sampling_steps, 1)
    batch_no = max(shared.state.batch_no, 0)
    batch_count = max(shared.state.batch_count, 0)

    current = step / steps if step > 0 and steps > 0 else 0
    batch = batch_no / batch_count if batch_no > 0 and batch_count > 0 else 1
    progress = round(min(1, current * batch), 2)

    elapsed = time.time() - shared.state.time_start if shared.state.time_start is not None else 0
    predicted = elapsed / progress if progress > 0 else None
    eta = predicted - elapsed if predicted is not None else None
    id_live_preview = req.id_live_preview
    live_preview = None
    textinfo = shared.state.textinfo
    if not active:
        id_live_preview = -1
        textinfo = "Queued" if queued else "Starting"


    debug_log(f'Progress: job="{shared.state.job}" active={active} progress={step}/{steps}/{progress} image={shared.state.current_image_sampling_step} request={id_live_preview} last={shared.state.id_live_preview} job={shared.state.preview_job} elapsed={elapsed:.3f}')

    if active and (req.id_live_preview != -1):
        have_image = shared.state.set_current_image()
        if have_image and shared.state.current_image is not None:
            try:
                buffered = io.BytesIO()
                rgb = shared.state.current_image.convert('RGB')
                rgb.save(buffered, format='jpeg', quality=60)
                b64 = base64.b64encode(buffered.getvalue())
                live_preview = f'data:image/jpeg;base64,{b64.decode("ascii")}'
            except Exception as e:
                log.error(f'Preview: image={shared.state.current_image} {str(e)}')
                live_preview = None
        else:
            live_preview = None

    id_live_preview = shared.state.id_live_preview
    # active = task_id is not None
    if not active:
        res = InternalProgressResponse(
            job='Starting',
            textinfo=textinfo,
            queued=queued,
            completed=completed,
        )
    else:
        res = InternalProgressResponse(
            job=shared.state.job,
            textinfo=textinfo,
            active=active,
            queued=queued,
            paused=shared.state.paused,
            skipped=shared.state.skipped,
            interrupted=shared.state.interrupted,
            completed=completed,
            debug=debug,
            progress=progress,
            step=step,
            steps=steps,
            batch_no=batch_no,
            batch_count=batch_count,
            job_timestamp=shared.state.job_timestamp,
            job_time=shared.state.time_start,
            eta=eta,
            live_preview=live_preview,
            id_live_preview=id_live_preview,
        )
    return res


def setup_progress_api():
    shared.api.add_api_route("/internal/progress", api_progress, methods=["POST"], response_model=InternalProgressResponse)
    Thread(target=check_idle_thread, daemon=True).start()
