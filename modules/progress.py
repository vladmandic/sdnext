import base64
import os
import io
import time
from threading import Lock
from pydantic import BaseModel, Field # pylint: disable=no-name-in-module
from modules import shared
from modules.logger import log


current_task = None
pending_tasks = {}
finished_tasks = []
recorded_results = []
recorded_results_limit = 2
_active_chat_operations = 0
_chat_operations_lock = Lock()
debug = os.environ.get('SD_VAE_DEBUG', None) is not None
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
    global current_task # pylint: disable=global-statement
    if current_task != id_task:
        log.debug(f'State: start id={id_task} name="{job_name}" pending={len(pending_tasks)} finished={len(finished_tasks)}')
        current_task = id_task
        pending_tasks.pop(id_task, None)


def record_results(id_task, res):
    recorded_results.append((id_task, res))
    if len(recorded_results) > recorded_results_limit:
        recorded_results.pop(0)


def finish_task(id_task):
    global current_task # pylint: disable=global-statement
    if current_task == id_task:
        log.debug(f'State: end id={id_task}')
        current_task = None
    if id_task not in finished_tasks:
        finished_tasks.append(id_task)
    if len(finished_tasks) > 1024*1024:
        finished_tasks.pop(0)


def add_task_to_queue(id_job):
    pending_tasks[id_job] = time.time()


def get_tasks():
    return {
        "current": current_task,
        "pending": list(pending_tasks.keys()),
        "finished": finished_tasks,
        "results": recorded_results,
    }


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
    active = (req.id_task == current_task) or (req.id_task == 'undefined' and is_chat_operation_active())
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
    # active = current_task is not None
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
