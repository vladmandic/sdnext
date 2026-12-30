import os
import re
import sys
import uuid
import time
import datetime as dt
from modules.logger import log
from modules.errors import display


debug_output = os.environ.get('SD_STATE_DEBUG', None)
debug_history = debug_output or os.environ.get('SD_STATE_HISTORY', None)


class State:
    state_history = []
    job_history = 0
    task_history = 0
    image_history = 0
    latent_history = 0
    id = 0
    results = []
    skipped = False
    interrupted = False
    error = ''
    paused = False
    started = False
    ended = False
    job = ""
    job_no = 0
    job_count = 0
    batch_no = 0
    batch_count = 0
    frame_count = 0
    total_jobs = 0
    job_timestamp = '0'
    _sampling_step = 0
    sampling_steps = 0
    timestep = 0
    current_latent = None
    current_noise_pred = None
    current_sigma = None
    current_sigma_next = None
    current_image = None
    current_image_sampling_step = -1
    preview_thread = None # thread running a full vae preview decode, which is not a pipeline stage
    id_live_preview = 0
    textinfo = None
    prediction_type = "epsilon"
    api = False
    disable_preview = False
    preview_job = -1
    time_start = None
    time_end = None
    duration = None
    need_restart = False
    server_start = time.time()
    oom = False

    def __init__(self):
        log.debug(f'State initialized: id={id(self)}')

    def __str__(self) -> str:
        status = ' '
        status += 'skipped ' if self.skipped else ''
        status += 'interrupted ' if self.interrupted else ''
        status += 'failed ' if self.error else ''
        status += 'paused ' if self.paused else ''
        status += 'restart ' if self.need_restart else ''
        status += 'oom ' if self.oom else ''
        status += 'api ' if self.api else ''
        fn = f'{sys._getframe(2).f_code.co_name}:{sys._getframe(1).f_code.co_name}' # pylint: disable=protected-access
        return f'State(id={self.id} ts={self.job_timestamp} job="{self.job}" jobs={self.job_no+1}/{self.job_count}/{self.total_jobs} step={self.sampling_step}/{self.sampling_steps} preview={self.preview_job}/{self.id_live_preview}/{self.current_image_sampling_step} status="{status.strip()}" image={self.current_image} timestep={self.timestep} latent={list(self.current_latent.shape) if self.current_latent is not None else None} fn={fn})'

    @property
    def sampling_step(self):
        return self._sampling_step

    @sampling_step.setter
    def sampling_step(self, value):
        self._sampling_step = value
        if debug_output:
            log.trace(f'State step: {self}')

    def skip(self):
        log.debug('State: skip requested')
        # self.job = 'Skip'
        self.skipped = True

    def interrupt(self):
        log.debug('State: interrupt requested')
        # self.job = 'Interrupt'
        self.interrupted = True

    def fail(self, e: Exception | str):
        """Stop the job on an error; error tells a failed pass from a user interrupt."""
        self.error = str(e) or type(e).__name__
        self.interrupted = True

    def pause(self):
        self.paused = not self.paused
        log.debug(f'State: {"pause" if self.paused else "continue"} requested')

    def nextjob(self):
        import modules.devices
        self.do_set_current_image()
        self.job_no += 1
        # self.sampling_step = 0
        self.current_image_sampling_step = -1
        if debug_output:
            log.trace(f'State next: {self}')
        modules.devices.torch_gc()

    def dict(self):
        obj = {
            "skipped": self.skipped,
            "interrupted": self.interrupted,
            "job": self.job,
            "job_count": self.job_count,
            "job_timestamp": self.job_timestamp,
            "job_no": self.job_no,
            "sampling_step": self.sampling_step,
            "sampling_steps": self.sampling_steps,
        }
        return obj

    def status(self):
        from modules import progress
        from modules.api import models
        res = models.ResStatus(
            task=self.job,
            current=progress.task_id or '',
            id=self.id,
            job=max(self.job_no, 0),
            jobs=max(self.frame_count, self.job_count, self.job_no),
            total=self.total_jobs,
            timestamp=self.job_timestamp if self.job != '' else None,
            step=self.sampling_step,
            steps=self.sampling_steps,
            queued=len(progress.pending_tasks),
            status='unknown',
            uptime = round(time.time() - self.server_start)
        )
        res.step = res.steps * res.job + res.step
        res.steps = res.steps * res.jobs
        res.progress = round(min(1, abs(res.step / res.steps) if res.steps > 0 else 0), 2)
        res.elapsed = round(time.time() - self.time_start, 2) if self.time_start is not None else None
        predicted = round(res.elapsed / res.progress, 2) if res.progress > 0 and res.elapsed is not None else None
        res.eta = round(predicted - res.elapsed, 2) if predicted is not None else None
        if self.paused:
            res.status = 'paused'
        elif self.error:
            res.status = 'failed'
        elif self.interrupted:
            res.status = 'interrupted'
        elif self.skipped:
            res.status = 'skipped'
        elif self.ended:
            res.status = 'idle'
        else:
            res.status = 'running' if self.job != '' else 'idle'
        return res

    def find(self, task_id:str):
        for job in reversed(self.state_history):
            if job['id'] == task_id:
                return job
        return None

    def history(self, op: str, task_id: str | None = None, results: list | None = None, title: str | None = None, timestamp: float | None = None, duration: float | None = None):
        if results is None:
            results = []
        job = {
            'id': task_id or self.id,
            'job': (self.job if title is None else title).lower(),
            'op': op.lower(),
            'timestamp': self.time_start if timestamp is None else timestamp,
            'duration': self.duration if duration is None else duration,
            'outputs': results,
         }
        self.state_history.append(job)
        l = len(self.state_history)
        if l > 10000:
            del self.state_history[0]
        if debug_history:
            log.trace(f'State history: jobs={l} {job}')

    def record(self, title: str) -> 'Record':
        """Side job such as a save: history entries under its own id, the running job is left as it is."""
        return Record(self, title)

    def outputs(self, results):
        if isinstance(results, list):
            self.results += results
        else:
            self.results.append(results)
        if len(self.results) > 0:
            self.history('output', self.id, results=self.results)

    def get_id(self, task_id: str | None = None):
        if task_id is None or task_id == 0:
            task_id = uuid.uuid4().hex[:15]
        if not isinstance(task_id, str):
            task_id = str(task_id)
        match = re.search(r'\((.*?)\)', task_id)
        return match.group(1) if match else task_id

    def clear(self):
        self.id = ''
        self.job = ''
        self.job_count = 0
        self.job_no = 0
        self.frame_count = 0
        self.preview_job = -1
        self.timestep = 0
        self.duration = None
        self.paused = False
        self.skipped = False
        self.interrupted = False
        self.results = []

    def begin(self, title="", task_id=0, api=None) -> int:
        self.error = '' # clear here, not in clear(): the error outlives stage and job ends so handlers read it after the end calls
        self.clear()
        import modules.devices
        self.started = True
        self.job_history += 1
        self.total_jobs += 1
        self.current_image = None
        self.current_image_sampling_step = -1
        self.current_latent = None
        self.current_noise_pred = None
        self.current_sigma = None
        self.current_sigma_next = None
        self.id_live_preview = 0
        self.id = self.get_id(task_id)
        self.job = title
        self.job_count = 1 # cannot be less than 1 on new job
        self.batch_no = 0
        self.batch_count = 0
        self.job_timestamp = dt.datetime.now().strftime("%Y%m%d%H%M%S")
        self.timestep = 0
        self._sampling_step = 0
        self.sampling_steps = 0
        self.textinfo = None
        self.prediction_type = "epsilon"
        self.api = api if api is not None else False
        self.time_start = time.time()
        self.history('begin', self.id)
        if debug_output:
            log.trace(f'State begin: {self}')
        modules.devices.torch_gc()
        return self.id

    def end(self, task_id=None, api=None):
        import modules.devices
        if debug_output:
            log.trace(f'State end: {self}')
        if task_id is not None:
            prev_job = self.find(task_id)
            if prev_job is not None:
                self.id = prev_job['id']
                self.job = prev_job['job']
                self.duration = round(time.time() - prev_job['timestamp'], 3) if prev_job['timestamp'] is not None else None
        self.time_end = time.time()
        self.ended = True
        if api is not None:
            self.api = api
        self.history('end', task_id or self.id)
        # self.clear()
        modules.devices.torch_gc()

    def step(self, step:int=1):
        self.sampling_step += step

    def update(self, job:str, steps:int=0, jobs:int=0):
        self.task_history += 1
        # self._sampling_step = 0
        if job == 'Ignore':
            return
        elif job == 'Grid':
            self.sampling_steps = steps
            self.job_count = jobs
        else:
            self.sampling_steps += (steps * jobs)
            self.job_count += jobs
        # self.job = job
        if debug_output:
            log.trace(f'State update: {self} steps={steps} jobs={jobs}')

    def set_current_image(self):
        if self.job == 'VAE' or self.job == 'Upscale': # avoid generating preview while vae is running
            return False
        from modules.shared import cmd_opts
        if cmd_opts.lowvram or self.api or self.disable_preview:
            return False
        return self.do_set_current_image()

    def do_set_current_image(self):
        from modules import shared, images, sd_samplers_common
        if self.disable_preview or (self.preview_job == self.job_no) or (self.current_image_sampling_step == self.sampling_step):
            return False
        if shared.opts.live_preview_force and not self.api:
            return True # handled in callback directly
        if (shared.opts.show_progress_type == "None") and (shared.history.last_image is not None):
            last_image = images.image_grid(shared.history.last_image)
            self.assign_current_image(last_image)
            return True

        sample, noise_pred = self.current_latent, self.current_noise_pred # read once, the step callback replaces both from another thread
        if sample is not None:
            try:
                self.preview_job = self.job_no
                self.current_image_sampling_step = self.sampling_step
                try: # sigma correction
                    if (noise_pred is not None) and (self.current_sigma is not None) and (self.current_sigma_next is not None) and (noise_pred.shape == sample.shape):
                        original_sample = sample - (noise_pred * (self.current_sigma_next-self.current_sigma))
                        if self.prediction_type in {"epsilon", "flow_prediction"}:
                            sample = original_sample - (noise_pred * self.current_sigma)
                        elif self.prediction_type == "v_prediction":
                            sample = noise_pred * (-self.current_sigma / (self.current_sigma**2 + 1) ** 0.5) + (original_sample / (self.current_sigma**2 + 1)) # pylint: disable=invalid-unary-operand-type
                except Exception:
                    pass # ignore sigma errors
                image = sd_samplers_common.samples_decode(sample)
                self.assign_current_image(image)
                return True
            except Exception as e:
                self.preview_job = -1
                log.error(f'State image: last={self.id_live_preview} step={self.sampling_step} {e}')
                display(e, 'State image')
                return False
        elif self.current_image is not None:
            self.preview_job = self.job_no
            self.assign_current_image(self.current_image)
            return True
        else:
            pass
        return False

    def assign_current_image(self, image):
        self.current_image = image
        self.id_live_preview += 1
        self.preview_job = -1


class Record:
    """History entries of a side job; call end() once, with the written files in outputs."""

    def __init__(self, state: State, title: str):
        self.state = state
        self.title = title
        self.id = state.get_id()
        self.timestamp = time.time()
        self.outputs: list[str] = []
        state.history('begin', self.id, title=title, timestamp=self.timestamp)

    def end(self):
        if len(self.outputs) > 0:
            self.state.history('output', self.id, results=self.outputs, title=self.title, timestamp=self.timestamp)
        now = time.time()
        self.state.history('end', self.id, title=self.title, timestamp=now, duration=round(now - self.timestamp, 3))
