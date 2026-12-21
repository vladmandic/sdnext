from __future__ import annotations
import os
from datetime import datetime, timezone
import git
from modules import shared, errors
from modules.logger import log
from modules.paths import extensions_dir, extensions_builtin_dir, script_path


extensions: list[Extension] = []
if not os.path.exists(extensions_dir):
    os.makedirs(extensions_dir)


def parse_isotime(time_string: str) -> datetime:
    # If Python minimum version is 3.11+, this function can be replaced with datetime.fromisoformat()
    trimmed = time_string.rstrip("Z")
    if "." in trimmed:
        trimmed = trimmed.split(".")[0]
    match len(trimmed):
        case 16:
            return datetime.strptime(trimmed, "%Y-%m-%dT%H:%M").replace(tzinfo=timezone.utc)
        case 19:
            return datetime.strptime(trimmed, "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)
        case _:
            raise ValueError(f"Unexpected time string format: '{time_string}'")


def format_dt(d: datetime, seconds = False) -> str:
    if d.tzinfo is None:
        return d.strftime('%Y-%m-%d %H:%M')
    if seconds:
        return d.astimezone(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')
    return d.astimezone(timezone.utc).strftime('%Y-%m-%d %H:%M')


def ts2utc(timestamp: int) -> datetime:
    try:
        return datetime.fromtimestamp(timestamp, timezone.utc)
    except Exception:
        return datetime(2000, 1, 1, tzinfo=timezone.utc)


def active() -> list[Extension]:
    if shared.opts.disable_all_extensions == "all":
        return []
    elif shared.opts.disable_all_extensions == "user" or shared.cmd_opts.safe:
        return [x for x in extensions if x.enabled and x.is_builtin]
    else:
        return [x for x in extensions if x.enabled]


def temp_disable_extensions():
    disable_diffusers = [
        'sd-webui-controlnet',
        'multidiffusion-upscaler-for-automatic1111',
        'a1111-sd-webui-lycoris',
        'sd-webui-animatediff',
        'sdnq',
    ]
    disable_obsolete = [
        'Lora',
        'stable-diffusion-webui-rembg',
        'sd-extension-framepack',
        'sd-extension-nudenet',
        'sd-extension-promptgen',
        'sd-extension-system-info'
    ]
    disabled = []
    if not shared.cmd_opts.enso:
        disabled.append('enso')

    # resolve UI theme type and name; assume ModernUI theme if type is not specified
    cmd_theme = shared.cmd_opts.theme.strip() if shared.cmd_opts.theme is not None else None
    if cmd_theme:
        if '/' in cmd_theme:
            theme_type, theme_name = cmd_theme.split('/', 1)
        elif cmd_theme.lower() in ('standard', 'modern', 'none', 'gradio', 'huggingface'):
            theme_type, theme_name = cmd_theme, None
        else:
            theme_type, theme_name = 'modern', cmd_theme
    else:
        theme_type, theme_name = shared.opts.theme_type, shared.opts.gradio_theme
    theme_type = theme_type.lower()

    # match theme name case-insensitively against available theme files
    theme_folder = None
    if theme_type == 'standard':
        theme_folder = os.path.join(script_path, 'ui', 'css')
    elif theme_type == 'modern':
        theme_folder = os.path.join(extensions_builtin_dir, 'sdnext-modernui', 'themes')
    themes = []
    if theme_folder is not None and os.path.isdir(theme_folder):
        themes = [os.path.splitext(f)[0] for f in os.listdir(theme_folder) if f.endswith('.css')]
    if theme_name and themes:
        matched = next((x for x in themes if x.casefold() == theme_name.casefold()), None)
        if matched is not None:
            theme_name = matched

    if theme_type == 'standard':
        shared.opts.data['theme_type'] = 'Standard'
        shared.opts.data['gradio_theme'] = theme_name or 'black-teal'
        disabled.append('sdnext-modernui')
    elif theme_type == 'modern':
        shared.opts.data['theme_type'] = 'Modern'
        shared.opts.data['gradio_theme'] = theme_name or 'Default'
    elif theme_type in ('gradio', 'huggingface'):
        shared.opts.data['theme_type'] = 'None'
        shared.opts.data['gradio_theme'] = f'{theme_type}/{theme_name}' if theme_name else f'{theme_type}/default'
        disabled.append('sdnext-modernui')
    elif theme_type == 'none':
        shared.opts.data['theme_type'] = 'None'
        if theme_name and theme_name.split('/', 1)[0].lower() in ('gradio', 'huggingface'):
            shared.opts.data['gradio_theme'] = theme_name
        else:
            shared.opts.data['gradio_theme'] = 'gradio/default'
        disabled.append('sdnext-modernui')
    else:
        log.error(f'UI theme invalid: theme="{cmd_theme}" available={["standard/*", "modern/*", "none/*"]} fallback="modern/Default"')
        shared.opts.data['theme_type'] = 'Modern'
        shared.opts.data['gradio_theme'] = 'Default'

    for ext in disable_diffusers:
        if ext.lower() not in shared.opts.disabled_extensions:
            disabled.append(ext)
    for ext in disable_obsolete:
        if ext.lower() not in shared.opts.disabled_extensions:
            disabled.append(ext)

    shared.cmd_opts.controlnet_loglevel = 'WARNING'
    return disabled


class Extension:
    def __init__(self, name, path, enabled=True, is_builtin=False):
        self.name = name
        self.git_name = ''
        self.path = path
        self.enabled = enabled
        self.status = ''
        self.can_update = False
        self.is_builtin = is_builtin
        self.commit_hash = ''
        self.commit_date = None
        self.version = ''
        self.description = ''
        self.branch = None
        self.remote = None
        self.have_info_from_repo = False
        self.mtime = "2000-01-01T00:00Z"
        self.ctime = "2000-01-01T00:00Z"

    def __str__(self):
        return f'Extension(name="{self.name}", path="{self.path}", enabled={self.enabled}, is_builtin={self.is_builtin}, status="{self.status}", can_update={self.can_update}, commit_hash="{self.commit_hash}", commit_date={self.commit_date}, version="{self.version}", description="{self.description}", branch="{self.branch}", remote="{self.remote}", mtime="{self.mtime}", ctime="{self.ctime}")'

    def read_info(self, force=False):
        if self.have_info_from_repo and not force:
            return
        self.have_info_from_repo = True
        repo = None
        self.mtime = datetime.fromtimestamp(os.path.getmtime(self.path)).isoformat() + 'Z'
        self.ctime = datetime.fromtimestamp(os.path.getctime(self.path)).isoformat() + 'Z'
        try:
            if os.path.exists(os.path.join(self.path, ".git")):
                repo = git.Repo(self.path)
        except Exception as e:
            errors.display(e, f'github info from {self.path}')
        if repo is None or repo.bare:
            self.remote = None
        else:
            try:
                self.status = 'unknown'
                if len(repo.remotes) == 0:
                    log.debug(f"Extension: no remotes info repo={self.name}")
                    return
                self.git_name = repo.remotes.origin.url.split('.git')[0].split('/')[-1]
                self.description = repo.description
                if self.description is None or self.description.startswith("Unnamed repository"):
                    self.description = "[No description]"
                self.remote = next(repo.remote().urls, None)
                head = repo.head.commit
                self.commit_date = repo.head.commit.committed_date
                try:
                    if repo.active_branch:
                        self.branch = repo.active_branch.name
                except Exception:
                    self.branch = 'unknown'
                self.commit_hash = head.hexsha
                self.version = f"<p>{self.commit_hash[:8]}</p><p>{format_dt(ts2utc(self.commit_date))}</p>"
            except Exception as ex:
                log.error(f"Extension: failed reading data from git repo={self.name}: {ex}")
                self.remote = None

    def list_files(self, subdir: str, extension: str):
        from modules.scripts_manager import ScriptFile
        dirpath = os.path.join(self.path, subdir)
        res: list[ScriptFile] = []
        if not os.path.isdir(dirpath):
            return res
        for filename in sorted(os.listdir(dirpath)):
            if not filename.endswith(".py") and not filename.endswith(".js") and not filename.endswith(".mjs"):
                continue
            priority = '50'
            if os.path.isfile(os.path.join(dirpath, "..", ".priority")):
                with open(os.path.join(dirpath, "..", ".priority"), encoding="utf-8") as f:
                    priority = str(f.read().strip())
            res.append(ScriptFile(self.path, filename, os.path.join(dirpath, filename), priority))
            if priority != '50':
                log.debug(f'Extension priority override: {os.path.dirname(dirpath)}:{priority}')
        res = [x for x in res if os.path.splitext(x.path)[1].lower() == extension and os.path.isfile(x.path)]
        return res

    def check_updates(self):
        try:
            repo = git.Repo(self.path)
        except Exception:
            self.can_update = False
            return
        for fetch in repo.remote().fetch(dry_run=True):
            if fetch.flags != fetch.HEAD_UPTODATE:
                self.can_update = True
                self.status = "new commits"
                return
        try:
            origin = repo.rev_parse('origin')
            if repo.head.commit != origin:
                self.can_update = True
                self.status = "behind HEAD"
                return
        except Exception:
            self.can_update = False
            self.status = "unknown (remote error)"
            return
        self.can_update = False
        self.status = "latest"

    def git_fetch(self, commit='origin'):
        repo = git.Repo(self.path)
        # Fix: `error: Your local changes to the following files would be overwritten by merge`,
        # because WSL2 Docker set 755 file permissions instead of 644, this results to the error.
        repo.git.fetch(all=True)
        repo.git.reset('origin', hard=True)
        repo.git.reset(commit, hard=True)
        self.have_info_from_repo = False


def list_extensions():
    extensions.clear()
    if not os.path.isdir(extensions_dir):
        return
    if shared.opts.disable_all_extensions == "all" or shared.opts.disable_all_extensions == "user":
        log.warning(f"Option set: Disable extensions: {shared.opts.disable_all_extensions}")
    extension_paths = []
    extension_names = []
    extension_folders = [extensions_builtin_dir] if shared.cmd_opts.safe else [extensions_builtin_dir, extensions_dir]
    for dirname in extension_folders:
        if not os.path.isdir(dirname):
            return
        for extension_dirname in sorted(os.listdir(dirname)):
            path = os.path.join(dirname, extension_dirname)
            if not os.path.isdir(path):
                continue
            if extension_dirname in extension_names:
                log.info(f'Skipping conflicting extension: {path}')
                continue
            extension_names.append(extension_dirname)
            extension_paths.append((extension_dirname, path, dirname == extensions_builtin_dir))
    if shared.opts.theme_type == 'Modern' and 'sdnext-modernui' in shared.opts.disabled_extensions:
        shared.opts.disabled_extensions.remove('sdnext-modernui')
    disabled_extensions = [e.lower() for e in shared.opts.disabled_extensions + temp_disable_extensions()]
    for dirname, path, is_builtin in extension_paths:
        enabled = dirname.lower() not in disabled_extensions
        extension = Extension(name=dirname, path=path, enabled=enabled, is_builtin=is_builtin)
        extensions.append(extension)
    enabled = [e.name for e in extensions if e.enabled]
    disabled = [e.name for e in extensions if not e.enabled]
    log.debug(f'Extensions: enabled={enabled} disabled={disabled}')
