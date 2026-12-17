# Shared batch-processing helpers for caption/tagger modules
import os
from pathlib import Path
import rich.progress as rp
from PIL import Image
from modules import shared
from modules.logger import log, console

# Image extensions handled by the tagger batch paths (deepbooru, waifudiffusion)
TAG_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.webp', '.bmp', '.gif')


def collect_batch_files(batch_files, batch_folder, batch_str, recursive: bool, extensions=TAG_EXTENSIONS) -> list:
    """Collect image file list from gradio file-picker values and an optional folder path."""
    image_files = []
    if batch_files is not None:
        image_files += [f.name for f in batch_files]
    if batch_folder is not None:
        image_files += [f.name for f in batch_folder]
    if batch_str is not None and len(batch_str) > 0 and os.path.exists(batch_str) and os.path.isdir(batch_str):
        folder_path = Path(batch_str.strip())
        for ext in extensions:
            image_files.extend(str(p) for p in (folder_path.rglob(f'*{ext}') if recursive else folder_path.glob(f'*{ext}')))
    return image_files


def batch_tag(label: str, tag_fn, batch_files, batch_folder, batch_str, save_output: bool = True, save_append: bool = False, recursive: bool = False, kwargs: dict | None = None, start=None, stop=None) -> str:
    """Run a tagger batch over the collected image files.

    Args:
        label: progress-bar and log prefix (e.g. 'DeepBooru')
        tag_fn: callable taking (image, **kwargs) and returning a tag string
        batch_files/batch_folder/batch_str: file-picker inputs for collect_batch_files()
        save_output: save caption to .txt files
        save_append: append to existing caption files
        recursive: recursively process subfolders
        kwargs: additional arguments passed to tag_fn()
        start/stop: optional callbacks run before/after the batch loop (e.g. model warmup/idle)

    Returns:
        Combined tag results, one line per file
    """
    image_files = collect_batch_files(batch_files, batch_folder, batch_str, recursive)
    if not image_files:
        log.warning(f'{label} batch: no images found')
        return ''

    import time
    t0 = time.time()
    jobid = shared.state.begin(f'{label} Batch')
    results = []
    if start is not None:
        start()

    pbar = rp.Progress(rp.TextColumn(f'[cyan]{label}:'), rp.BarColumn(), rp.MofNCompleteColumn(), rp.TaskProgressColumn(), rp.TimeRemainingColumn(), rp.TimeElapsedColumn(), rp.TextColumn('[cyan]{{task.description}}'), console=console)
    with pbar:
        task = pbar.add_task(total=len(image_files), description='starting...')
        for file in image_files:
            file_name = os.path.basename(file)
            pbar.update(task, advance=1, description=file_name)
            try:
                if shared.state.interrupted:
                    log.info(f'{label} batch: interrupted')
                    break
                image = Image.open(file)
                tags_str = tag_fn(image, **(kwargs or {}))
                if save_output:
                    from modules.caption import tagger
                    tagger.save_tags_to_file(Path(file), tags_str, save_append)
                results.append(f'{file_name}: {tags_str[:100]}...' if len(tags_str) > 100 else f'{file_name}: {tags_str}')
            except Exception as e: # pylint: disable=broad-exception-caught
                log.error(f'{label} batch: file="{file}" error={e}')
                results.append(f'{file_name}: ERROR - {e}')

    if stop is not None:
        stop()
    elapsed = time.time() - t0
    log.info(f'{label} batch: complete images={len(results)} time={elapsed:.1f}s')
    shared.state.end(jobid)

    return '\n'.join(results)
