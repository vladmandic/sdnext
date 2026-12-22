from functools import lru_cache
import os
import re
import sys
import json
import time
import shutil
import locale
import socket
import logging
import platform
import subprocess
import cProfile
import importlib
import importlib.util
import importlib.metadata


class Dot(dict): # dot notation access to dictionary attributes
    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__

class Torch(dict):
    def set(self, **kwargs):
        for k, v in kwargs.items():
            self[k] = v


# target commit hashes for specific packages
diffusers_target = '425127b36f63574a259a2099f66400cae821c37c' # diffusers commit hash == 0.43.0.dev == 12-18-2026
transformers_target = 'c748111b3bb4d97df452f0fe60e63c480beb6fe6' # transformers commit hash == 5.23.0.dev == 11-18-2026
sdnq_target = 'ee46049662137817c8f73b2d62bde86b5f83d93f' # sdnq commit hash == 0.3.2.dev == 12-19-2026

git_commit = "unknown"
diffusers_commit = "unknown"
transformers_commit = "unknown"
sdnq_commit = "unknown"
version = {
    'app': 'sd.next',
    'updated': 'unknown',
    'branch': 'unknown',
    'commit': 'unknown',
    'url': 'unknown',
    'ui': 'unknown',
    'kanvas': 'unknown',
    'sdnq': 'unknown'
}
log = logging.getLogger('sdnext.installer')
debug = log.debug if os.environ.get('SD_INSTALL_DEBUG', None) is not None else lambda *args, **kwargs: None
setuptools, distutils = None, None # defined via ensure_base_requirements

pip_log = '--log pip.log' if os.environ.get('SD_PIP_DEBUG', None) is not None else ''
log_file = os.path.join(os.path.dirname(__file__), 'sdnext.log')
hostname = socket.gethostname()
log_rolled = False
first_call = True
quick_allowed = True
errors = []
opts = {}
hf_offline_environment = {key: os.environ.get(key) for key in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE')}
args = Dot({
    'debug': False,
    'reset': False,
    'profile': False,
    'upgrade': False,
    'skip_extensions': False,
    'skip_requirements': False,
    'skip_git': False,
    'skip_torch': False,
    'use_ipex': False,
    'use_cuda': False,
    'use_rocm': False,
    'use_openvino': False,
    'use_vulkan': False,
    'experimental': False,
    'test': False,
    'tls_selfsign': False,
    'reinstall': False,
    'version': False,
    'ignore': False,
    'uv': False,
})
restart_required = False
extensions_commit = { # force specific commit for extensions
    'sd-webui-controlnet': 'ecd33eb',
    'adetailer': 'a89c01d'
    # 'stable-diffusion-webui-images-browser': '27fe4a7',
}
control_extensions = [ # extensions marked as safe for control ui
    'NudeNet',
    'IP Adapters',
    'Remove background',
]
gpu_info = []
torch_info = Torch()


try:
    from modules.timer import init
    ts = init.ts
    elapsed = init.elapsed
except Exception:
    ts = lambda *args, **kwargs: None # pylint: disable=unnecessary-lambda-assignment
    elapsed = lambda *args, **kwargs: None # pylint: disable=unnecessary-lambda-assignment


@lru_cache
def get_logfile():
    from modules.logger import get_console_theme_file
    log_size = os.path.getsize(log_file) if os.path.exists(log_file) else 0
    log.info(f'Logger: file="{os.path.abspath(log_file)}" theme="{get_console_theme_file()}" level={logging.getLevelName(logging.DEBUG if args.debug else logging.INFO)} host="{hostname}" size={log_size} mode={"append" if not log_rolled else "create"}')
    return log_file


def custom_excepthook(exc_type, exc_value, exc_traceback):
    import traceback
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc_value, exc_traceback)
        return
    log.error(f"Uncaught exception occurred: type={exc_type} value={exc_value}")
    if exc_traceback:
        format_exception = traceback.format_tb(exc_traceback)
        for line in format_exception:
            subline = line.split('\n')
            for sub in subline:
                log.error(repr(sub))


def print_dict(d):
    if d is None:
        return ''
    return ' '.join([f'{k}={v}' for k, v in d.items()])


secret_args = ['auth', 'api_auth'] # cli options whose values never reach the log or the api


def mask_args(argv: list, parsed) -> list:
    values = [v for v in (getattr(parsed, name, None) for name in secret_args) if v]
    masked = []
    for arg in argv:
        flag, _sep, value = arg.partition('=')
        if arg in values:
            masked.append('***')
        elif value in values:
            masked.append(f'{flag}=***')
        else:
            masked.append(arg)
    return masked


def mask_dict(d: dict) -> dict:
    return {k: '***' if (k in secret_args and v) else v for k, v in d.items()}


def env_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return str(value).strip().lower() in ('1', 'true', 'yes', 'on')


def print_profile(profiler: cProfile.Profile, msg: str):
    profiler.disable()
    from modules.errors import profile_print
    profile_print(msg, local_profiler=profiler)


def profile(*_args, **_kwargs):
    # legacy to avoid import errors
    pass


def package_version(package):
    try:
        return importlib.metadata.version(package)
    except Exception:
        return None


def package_spec(package):
    try:
        return importlib.metadata.distribution(package)
    except Exception:
        try:
            return importlib.metadata.distribution(package.lower())
        except Exception:
            try:
                return importlib.metadata.distribution(package.replace('_', '-'))
            except Exception:
                return None


def package_commit(spec):
    try:
        direct_url = json.loads(spec.read_text('direct_url.json'))
        return direct_url.get('vcs_info', {}).get('commit_id', '')
    except Exception:
        return ''


# check if package is installed
def installed(package, friendly: str | None = None, quiet = False): # pylint: disable=redefined-outer-name
    t_start = time.time()
    ok = True
    try:
        if friendly:
            pkgs = friendly.split()
        else:
            pkgs = [p for p in package.split() if not p.startswith('-') and not p.startswith('=') and not p.startswith('git+')]
            pkgs = [p.split('/')[-1] for p in pkgs] # get only package name if installing from url
        for pkg in pkgs:
            if pkg is None or pkg == '':
                continue
            if '!=' in pkg:
                p = pkg.split('!=')
                return True # check for not equal always return true
            elif '>=' in pkg:
                p = pkg.split('>=')
            else:
                p = pkg.split('==')
            if p[0] is None or p[0] == '':
                continue
            spec = package_spec(p[0])
            ok = ok and spec is not None
            if ok:
                pkg_version = package_version(p[0])
                if len(p) > 1:
                    exact = pkg_version == p[1]
                    if not exact and not quiet:
                        if args.experimental:
                            log.warning(f'Install: package="{p[0]}" installed={pkg_version} required={p[1]} allowing experimental')
                        else:
                            log.warning(f'Install: package="{p[0]}" installed={pkg_version} required={p[1]} updating...')
                            global restart_required # pylint: disable=global-statement
                            restart_required = True
                    ok = ok and (exact or args.experimental)
            else:
                if not quiet:
                    log.debug(f'Install: package="{p[0]}" install required')
        ts('installed', t_start)
        return ok
    except Exception as e:
        log.error(f'Install: package="{package}" {e}')
        ts('installed', t_start)
        return False


def uninstall(package, quiet = False):
    t_start = time.time()
    packages = package if isinstance(package, list) else [package]
    txt = ''
    for p in packages:
        if installed(p, p, quiet=True):
            if not quiet:
                log.warning(f'Package: {p} uninstall')
            if args.uv:
                _result, _txt = pip(f"uninstall {p} --quiet", ignore=True, quiet=True)
            else:
                _result, _txt = pip(f"uninstall {p} --yes --quiet", ignore=True, quiet=True)
            txt += _txt
    ts('uninstall', t_start)
    return txt


def uv_info():
    uv_version = None
    uv_cache_dir = None
    uv_cache_active = False
    uv_local = os.path.join(sys.prefix, "bin", "uv") # Prefer uv inside the venv
    if os.path.exists(uv_local):
        uv_version = subprocess.check_output([uv_local, "--version"], text=True).strip()
        uv_cache_dir = subprocess.check_output([uv_local, "cache", "dir"], text=True).strip()
    uv_global = shutil.which("uv") # Fallback: system uv
    if uv_global:
        uv_version = subprocess.check_output([uv_global, "--version"], text=True).strip()
        uv_cache_dir = subprocess.check_output([uv_global, "cache", "dir"], text=True).strip()
    uv_cache_disabled = os.environ.get("UV_NO_CACHE") == "1"
    site = next((p for p in sys.path if p.endswith(("site-packages", "dist-packages"))), None)
    if uv_cache_dir and not uv_cache_disabled and site:
        for root, _dirs, files in os.walk(site):
            for f in files:
                full = os.path.join(root, f)
                try:
                    st = os.stat(full)
                except FileNotFoundError:
                    continue
                if st.st_nlink > 1: # Hardlink count > 1 means deduped
                    uv_cache_active = True
                cache_path = os.path.join(uv_cache_dir, f) # Or check if inode matches something in cache
                if os.path.exists(cache_path):
                    if os.stat(cache_path).st_ino == st.st_ino:
                        uv_cache_active = True
    log.debug(f'Package manager: app=uv version="{uv_version}" folder="{uv_cache_dir}" dedup={uv_cache_active}')


def run(cmd: str | list[str], *nargs: str, **kwargs):
    options = {
        "check": False,
        "env": os.environ,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
    }
    options |= kwargs  # Override defaults with passed kwargs
    which = shutil.which(cmd if isinstance(cmd, str) else cmd[0])
    if which is None:
        log.warning(f'Run: command="{cmd}" not found in PATH')
    debug(f'Run: command="{cmd}" abs="{which}" nargs={nargs} kwargs={kwargs}')
    try:
        if isinstance(cmd, list):
            result = subprocess.run(cmd + list(nargs), **options, shell=False, text=True)
        else:
            argstr = " ".join(nargs)
            result = subprocess.run(f'"{cmd}" {argstr}', **options, shell=True, text=True)
    except FileNotFoundError:
        cwd = options.get("cwd")
        if cwd is not None and not os.path.isdir(cwd):
            message = f'Run: folder="{cwd}" not found'
        else:
            executable = cmd[0] if isinstance(cmd, list) and cmd else cmd
            message = f'Run: executable="{executable}" not found'
        log.error(message)
        raise FileNotFoundError(message) from None
    except Exception as e:
        log.error(f'Run: command="{cmd}" abs="{which}" exception: {str(e)}')
        raise
    stdout = (result.stdout or '').strip()
    stderr = (result.stderr or '').strip()
    if stderr:
        stdout += "\n" + stderr if stdout else stderr # Put newline between outputs only if stdout isn't empty
    return result, stdout


def cleanup_broken_packages():
    """Remove dist-info directories with missing RECORD files that uv may have left behind"""
    try:
        import site
        for site_dir in site.getsitepackages():
            if not os.path.isdir(site_dir):
                continue
            for entry in os.listdir(site_dir):
                if not entry.endswith('.dist-info'):
                    continue
                dist_info = os.path.join(site_dir, entry)
                record_file = os.path.join(dist_info, 'RECORD')
                if not os.path.isfile(record_file):
                    pkg_name = entry.split('-')[0]
                    log.warning(f'Install: package={pkg_name} path="{dist_info}" removing metadata')
                    shutil.rmtree(dist_info, ignore_errors=True)
    except Exception:
        pass


def install_progress() -> bool:
    """Live progress needs the log console on a terminal; SD_INSTALL_DEBUG keeps full capture instead"""
    if os.environ.get('SD_INSTALL_DEBUG', None) is not None:
        return False
    try:
        from modules.logger import console
        return console is not None and console.is_terminal
    except Exception:
        return False


def pip_raw_progress() -> bool:
    """pip 24.1 added --progress-bar raw"""
    try:
        major, minor = (package_version('pip') or '0.0').split('.')[:2]
        return (int(major), int(minor)) >= (24, 1)
    except Exception:
        return False


def pip_progress(cmdline: str, label: str) -> tuple[subprocess.CompletedProcess, str]:
    """Run pip with raw progress on a pipe and draw it as a download bar on the log console"""
    from rich.progress import Progress, TextColumn, BarColumn, DownloadColumn, TransferSpeedColumn, TimeRemainingColumn
    from modules.logger import console
    lines = []
    with subprocess.Popen(cmdline, shell=True, env=os.environ, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace', bufsize=1) as proc:
        with Progress(TextColumn('[cyan]{task.description}'), BarColumn(bar_width=None), DownloadColumn(), TransferSpeedColumn(), TimeRemainingColumn(), console=console, transient=True) as progress:
            task = progress.add_task(description=f'Install: {label[:48]}', total=None)
            for line in (proc.stdout or []):
                line = line.strip()
                if line.startswith('Progress '): # raw mode prints "Progress <done> of <total>" per chunk
                    parts = line.split()
                    if len(parts) == 4 and parts[1].isdigit() and parts[3].isdigit():
                        progress.update(task, completed=int(parts[1]), total=int(parts[3]))
                    continue
                lines.append(line)
                phase = line.split(' (')[0]
                if phase.startswith('Downloading '): # wheel name without python and platform tags
                    phase = 'Downloading ' + '-'.join(os.path.basename(phase[12:]).split('-')[:2])
                if phase.startswith(('Collecting ', 'Downloading ', 'Building wheel for ', 'Cloning ', 'Installing collected packages')):
                    progress.update(task, description=phase[:48])
        returncode = proc.wait()
    result = subprocess.CompletedProcess(cmdline, returncode, stdout='\n'.join(lines), stderr='')
    return result, result.stdout


def pip(arg: str, ignore: bool = False, quiet: bool = True, *, uv = True, constraints = True, fallback = True) -> tuple[subprocess.CompletedProcess | None, str]:
    t_start = time.time()
    originalArg = arg
    arg = arg.replace('>=', '==').strip()
    if opts.get('offline_mode', False):
        log.warning('Offline mode enabled')
        return None, 'offline'
    package = arg.replace("install", "").replace("--upgrade", "").replace("--no-deps", "").replace("--force-reinstall", "").strip()
    # uv = uv and args.uv and not package.startswith('git+')
    uv = uv and args.uv
    pipCmd = "uv pip" if uv else "pip"
    if not quiet and '-r ' not in arg:
        log.info(f'Install: package="{package}" mode={"uv" if uv else "pip"}')
    env_args = os.environ.get("PIP_EXTRA_ARGS", "").strip()
    all_args: list[str] = []
    if pip_log:
        all_args.append(pip_log)
    all_args.append(arg)
    if env_args:
        all_args.append(env_args)
    if constraints and "-c " not in env_args and arg.startswith("install"):
        all_args.append("-c constraints.txt")
    if not quiet:
        log.debug(f'Running: {pipCmd}="{" ".join(all_args)}"')

    progress = install_progress()
    if uv:
        result, output = run("uv", "pip", *all_args, f'--python "{sys.executable}"', stderr=None if progress else subprocess.PIPE) # uv draws its own progress when stderr is the terminal
    elif progress and arg.startswith('install') and pip_raw_progress():
        result, output = pip_progress(f'"{sys.executable}" -m pip {" ".join(all_args)} --progress-bar raw', package)
    else:
        result, output = run(sys.executable, "-m", pipCmd, *all_args)

    if uv and result.returncode != 0:
        if fallback:
            log.warning(f'Install: cmd="{pipCmd}" args="{" ".join(all_args)}" uv failed, attempting pip')
            debug(f'Install: uv pip error: {output}')
            cleanup_broken_packages()
            return pip(originalArg, ignore, quiet, uv=False)
        else:
            log.error(f'Install: {pipCmd}: args="{" ".join(all_args)}" code={result.returncode}')
    if os.environ.get('SD_INSTALL_DEBUG', None) is not None:
        log.debug(f'PIP cmd="{pipCmd}": {output}')
    if result.returncode != 0 and not ignore:
        errors.append(f'pip: {package}')
        # log.error(f'Install: {pipCmd}: args="{" ".join(all_args)}" code={result.returncode}')
        log.debug(f'Install: pip stdout={result.stdout} stderr={result.stderr} output={output}')
    ts('pip', t_start)
    return result, output


# install package using pip if not already installed
def install(package, friendly: str | None = None, ignore: bool = False, reinstall: bool = False, no_deps: bool = False, quiet: bool = False, force: bool = False, no_build_isolation: bool = False, fallback: bool = True, uv: bool = True):
    t_start = time.time()
    res = ''
    force = force or args.reinstall
    use_uv = uv and args.uv and package != "uv"
    if args.reinstall or args.upgrade:
        global quick_allowed # pylint: disable=global-statement
        quick_allowed = False
    if args.reinstall or reinstall or not installed(package, friendly, quiet=quiet):
        deps = '' if not no_deps else '--no-deps '
        isolation = '' if not no_build_isolation else '--no-build-isolation '
        cmd = f"install{' --upgrade' if not use_uv else ''}{' --force-reinstall' if force else ''} {deps}{isolation}{package}"
        res = pip(cmd, ignore=ignore, uv=use_uv, fallback=fallback)
    ts('install', t_start)
    return res


# execute git command
def git(arg: str, folder: str | None= None, ignore: bool = False, optional: bool = False): # pylint: disable=unused-argument
    t_start = time.time()
    if args.skip_git:
        return ''
    if 'google.colab' in sys.modules:
        return ''
    git_cmd = os.environ.get('GIT', "git")
    if git_cmd != "git":
        git_cmd = os.path.abspath(git_cmd)
    result, txt = run(git_cmd, arg, cwd=folder or ".")
    if result.returncode != 0 and not ignore:
        if folder is None:
            folder = 'root'
        if "couldn't find remote ref" in txt: # not a git repo
            log.error(f'Git: folder="{folder}" could not identify repository')
            errors.append(f'git: {folder}')
        elif "no submodule mapping found" in txt:
            log.warning(f'Git: folder="{folder}" submodules changed')
            errors.append(f'git: {folder}')
        elif 'or stash them' in txt:
            log.warning(f'Git: folder="{folder}" local changes detected')
            if folder != '.':
                errors.append(f'git: {folder}')
        else:
            log.error(f'Git: folder="{folder}" arg="{arg}" output={txt}')
            errors.append(f'git: {folder}')
    ts('git', t_start)
    return txt


def git_branch_commit(folder: str = ".") -> tuple[str, str]:
    result, _ = run(["git", "status", "--porcelain=v2", "--branch", "--untracked-files=no"], check=True, cwd=folder)
    branch_name = None
    commit_hash = None
    for line in result.stdout.splitlines():
        if line.startswith("# branch.head "):
            branch_name = line.removeprefix("# branch.head ")
        elif line.startswith("# branch.oid "):
            commit_hash = line.removeprefix("# branch.oid ")
    if branch_name is None or commit_hash is None or commit_hash == "(initial)":
        raise RuntimeError(f'Git: unable to read branch and commit: folder="{folder}"')
    return ("HEAD" if branch_name in {"detached", "(detached)"} else branch_name), commit_hash


# reattach as needed as head can get detached
def branch(folder=None):
    t_start = time.time()
    if not os.path.exists(os.path.join(folder or os.curdir, '.git')):
        return None
    branches = []
    detached = False
    try:
        b = git('branch --show-current', folder, optional=True)
        if b == '':
            branches = git('branch', folder).split('\n')
        marked = [x for x in branches if x.startswith('*')]
        if len(branches) > 0 and len(marked) > 0:
            b = marked[0]
            if ('detached' in b or 'HEAD' in b) and len(branches) > 1:
                detached = True
                b = branches[1].strip()
                log.debug(f'Submodule: folder="{folder}" reattach={b} git detached head detected')
    except Exception:
        b = git('git rev-parse --abbrev-ref HEAD', folder, optional=True)

    if args.experimental or args.skip_git or args.skip_all:
        return b

    if b == 'main':
        tgt = 'main'
    elif b == 'master':
        tgt = 'master'
    else:
        tgt = b.split('\n')[0].replace('*', '').strip()
    if (tgt != b) or detached:
        log.debug(f'Submodule: folder="{folder}" branch="{b}" target="{tgt}"')
        git(f'checkout {tgt}', folder, ignore=True, optional=True)
        git('fetch', folder, ignore=True)
        git(f'merge --ff-only origin/{tgt}', folder, ignore=True)
    else:
        log.debug(f'Submodule: folder="{folder}" branch="{b}"')
    ts('branch', t_start)
    return tgt


# restart process
def restart(argv: list | None = None):
    argv = argv if isinstance(argv, list) else sys.argv
    log.critical('Restarting process...')
    executable = 'python' if sys.platform == 'win32' else sys.executable # posix python locates its venv from argv[0]; windows execv does not quote a path with spaces
    # Do not inherit flags set by our startup policy when the next process rereads config.
    # Preserve offline flags supplied by the user before launch.
    for key, value in hf_offline_environment.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
    os.execv(sys.executable, [executable] + argv)


# update git repository
def update(folder, keep_branch = False, rebase = True):
    t_start = time.time()
    try:
        git('config rebase.Autostash true')
    except Exception:
        pass
    arg = '--rebase --force' if rebase else ''
    if keep_branch:
        res = git(f'pull {arg}', folder)
        debug(f'Install update: folder={folder} args={arg} {res}')
    else:
        b = branch(folder)
        if b is None:
            res = git(f'pull {arg}', folder)
            debug(f'Install update: folder={folder} branch={b} args={arg} {res}')
        elif ' ' in b or '(' in b or ')' in b:
            res = f'Install update: folder="{folder}" branch="{b}" branch name invalid'
            log.error(res)
        else:
            res = git(f'pull origin {b} {arg}', folder)
            debug(f'Install update: folder={folder} branch={b} args={arg} {res}')
        if not args.experimental:
            commit = extensions_commit.get(os.path.basename(folder), None)
            if commit is not None:
                res = git(f'checkout {commit}', folder)
                debug(f'Install update: folder={folder} branch={b} args={arg} commit={commit} {res}')
    ts('update', t_start)
    return res


# clone git repository
def clone(url, folder, commithash=None):
    t_start = time.time()
    if os.path.exists(folder):
        if commithash is None:
            update(folder)
        else:
            current_hash = git('rev-parse HEAD', folder).strip()
            if current_hash != commithash:
                res = git('fetch', folder)
                debug(f'Install clone: {res}')
                git(f'checkout {commithash}', folder)
                return
    else:
        log.info(f'Cloning repository: {url}')
        git(f'clone "{url}" "{folder}"')
        if commithash is not None:
            git(f'-C "{folder}" checkout {commithash}')
    ts('clone', t_start)


@lru_cache
def get_platform():
    try:
        if platform.system() == 'Windows':
            release = platform.platform(aliased = True, terse = False)
        else:
            release = platform.release()
        return {
            'arch': platform.machine(),
            'cpu': f'"{platform.processor()}"',
            'system': f'"{platform.system()}"',
            'release': f'"{release}"',
            'locale': locale.getlocale(),
            'docker': os.environ.get('SD_DOCKER', None) is not None,
            'wsl': os.environ.get('WSL_DISTRO_NAME', None),
            # 'host': platform.node(),
            # 'version': platform.version(),
        }
    except Exception as e:
        return { 'error': e }


@lru_cache
def get_tools():
    try:
        return {
            'python': check_python(),
            'git': check_git(),
            'setuptools': package_version('setuptools'),
            'pip': package_version('pip'),
            'uv': check_uv(),
        }
    except Exception as e:
        return { 'error': e }


# check uv
@lru_cache
def check_uv():
    t_start = time.time()
    if args.quick:
        return None
    uv_version = package_version('uv')
    if uv_version is None:
        uv_cmd = shutil.which('uv')
        if uv_cmd is not None:
            result, _ = run([uv_cmd, '--version'], check=True)
            match = re.match(r'^\s*uv\s+(\d+(?:\.\d+)+(?:[A-Za-z0-9.+-]*))', result.stdout, re.IGNORECASE)
            if match is not None:
                uv_version = match.group(1)
    ts('uv', t_start)
    return uv_version


# check git version
@lru_cache
def check_git():
    t_start = time.time()
    if args.quick:
        return None
    if args.skip_git:
        return None

    git_cmd = os.environ.get('GIT', "git")
    git_version = None
    if shutil.which(git_cmd) is None:
        log.error('Git: not found')
        if not args.ignore:
            sys.exit(1)
    else:
        git_version = git('--version', folder=None, ignore=False)
        match = re.match(r'^\D*(\d+(?:\.\d+)+)', git_version.strip())
        if match is None:
            log.error(f'Git: unable to parse version="{git_version}" minimum required=2.25')
            if not args.ignore:
                sys.exit(1)
        else:
            git_version = match.group(1)
            if tuple(map(int, git_version.split('.'))) < (2, 25):
                log.error(f'Git: version={git_version} minimum required=2.25')
                if not args.ignore:
                    sys.exit(1)
        # log.debug(f'Git: version={git_version}')
    ts('git', t_start)
    return git_version


# check python version
@lru_cache
def check_python(supported_minors=None, experimental_minors=None, reason=None):
    if experimental_minors is None:
        experimental_minors = ()
    if supported_minors is None:
        supported_minors = ()
    if supported_minors is None or len(supported_minors) == 0:
        supported_minors = (10, 11, 12, 13)
        experimental_minors = (14, 15)
    t_start = time.time()
    ver = platform.python_version()
    log.info(f'Environment: python={ver} platform={platform.system()} bin="{sys.executable}" venv="{sys.prefix}"')
    if args.quick:
        return ver
    if sys.prefix == getattr(sys, "base_prefix", sys.prefix) and 'venv' not in sys.prefix.lower():
        log.warning('Python: virtual environment not detected')
    if int(sys.version_info.minor) == 9:
        log.error(f"Python: version={ver} is end-of-life")
    if int(sys.version_info.minor) == 10:
        log.warning(f"Python: version={ver} is not actively supported")
    if int(sys.version_info.minor) >= 12:
        os.environ.setdefault('SETUPTOOLS_USE_DISTUTILS', 'local') # hack for python 3.11 setuptools
    if int(sys.version_info.minor) >= 13:
        # log.warning(f"Python: version={ver} not all features are available")
        pass

    if (int(sys.version_info.major) == 3 and int(sys.version_info.minor) in supported_minors):
        pass
    elif (int(sys.version_info.major) == 3 and int(sys.version_info.minor) in experimental_minors) and args.experimental:
        log.warning(f"Python: version={sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro} experimental")
        if reason is not None:
            log.warning(f"Python: {reason}")
    elif args.ignore:
        log.warning(f"Python: version={sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro} ignore version check")
        if reason is not None:
            log.warning(f"Python: {reason}")
    else:
        log.error(f"Python: version={sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro} required=3.{supported_minors} incompatible")
        if reason is not None:
            log.warning(f"Python: {reason}")
        sys.exit(1)

    if ' ' in sys.executable:
        log.warning(f'Python: path="{sys.executable}" contains spaces which may cause issues')
    ts('python', t_start)
    return ver


# register sdnq package from github submodule
def register_sdnq():
    t_start = time.time()
    global sdnq_commit # pylint: disable=global-statement
    sdnq_ver = version.get('sdnq', 'unknown')
    sdnq_commit = sdnq_ver.split('@')[1] if '@' in sdnq_ver else 'unknown'
    core_branch = version.get('branch', 'unknown')
    locked = core_branch in ['master', 'main']
    if locked and (sdnq_commit not in sdnq_target):
        git('checkout ' + sdnq_target, folder='extensions-builtin/sdnq', ignore=True, optional=True)
        sdnq_commit = run('git', 'rev-parse HEAD', check=True, cwd='extensions-builtin/sdnq')[0].stdout.strip()[:8]
    os.environ.setdefault('SDNQ_LOGGER_NAME', 'sd')
    if not args.use_openvino:
        os.environ.setdefault('SDNQ_USE_OPENVINO_MM', '0')
    fn = os.path.join('extensions-builtin', 'sdnq', 'src', 'sdnq', '__init__.py')
    name = "sdnq"
    spec = importlib.util.spec_from_file_location(name, fn)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module) # this is where actual import happens
    import sdnq # pylint: disable=unused-import # test import
    log.debug(f'Initializing: sdnq version={sdnq.__version__} commit={sdnq_commit} locked={locked}')
    ts('sdnq', t_start)


# check diffusers version
def check_diffusers():
    t_start = time.time()
    if args.skip_all:
        return
    # if args.use_rocm or args.use_zluda:
    #     sha = '043ab2520f6a19fce78e6e060a68dbc947edb9f9' # lock diffusers versions for now
    pkg = package_spec('diffusers')
    parts = pkg.version.split('.') if pkg is not None else []
    minor = int(parts[1]) if len(parts) > 1 else -1
    global diffusers_commit # pylint: disable=global-statement
    diffusers_commit = package_commit(pkg) if minor > -1 else ''
    if (minor == -1) or ((diffusers_commit != diffusers_target) and (not args.experimental)):
        if minor == -1:
            log.info(f'Install: package="diffusers" commit={diffusers_target}')
        else:
            log.info(f'Update: package="diffusers" current={pkg.version} commit={diffusers_commit} target={diffusers_target}')
            uninstall('diffusers', quiet=True)
        if args.skip_git:
            log.warning('Git: marked as not available but required for diffusers installation')
        pip(f'install git+https://github.com/huggingface/diffusers@{diffusers_target}', ignore=False, quiet=True)
        diffusers_commit = diffusers_target
    ts('diffusers', t_start)


# check transformers version
def check_transformers():
    global transformers_commit # pylint: disable=global-statement
    t_start = time.time()
    if args.skip_all or args.skip_git or args.experimental:
        return
    pkg_transformers = package_spec('transformers')
    pkg_tokenizers = package_spec('tokenizers')
    target_tokenizers = '0.23.3'
    # Git commit-pinned version
    transformers_commit = package_commit(pkg_transformers)
    if args.reinstall or (pkg_transformers is None) or (pkg_transformers.version.startswith('4')) or (transformers_commit != transformers_target):
        if pkg_transformers is None:
            log.info(f'Install: package="transformers" commit={transformers_target}')
        else:
            log.info(f'Update: package="transformers" current={pkg_transformers.version} commit={transformers_commit} target={transformers_target}')
        uninstall('transformers', quiet=True)
        pip(f'install tokenizers=={target_tokenizers}', ignore=False, quiet=True)
        pip(f'install git+https://github.com/huggingface/transformers@{transformers_target}', ignore=False, quiet=True)
        transformers_commit = transformers_target
    if args.reinstall or (pkg_tokenizers is None) or (pkg_tokenizers.version != target_tokenizers):
        pip(f'install tokenizers=={target_tokenizers}', ignore=False, quiet=True)
    ts('transformers', t_start)


# check onnx version
def check_onnx():
    t_start = time.time()
    if args.skip_all or args.skip_requirements:
        return
    if int(sys.version_info.minor) >= 15:
        log.error('ONNX: onnxruntime does not support python==3.15')
        return
    if not installed('onnx', quiet=True):
        install('onnx', 'onnx', ignore=True)
    if not installed('onnxruntime', quiet=True) and not (installed('onnxruntime-gpu', quiet=True) or installed('onnxruntime-openvino', quiet=True) or installed('onnxruntime-training', quiet=True)): # allow either
        install(os.environ.get('ONNXRUNTIME_COMMAND', 'onnxruntime'), ignore=True)
    else:
        onnx_version = package_version('onnxruntime') or ''
        from packaging.version import InvalidVersion, Version
        try:
            update_onnxruntime = Version(onnx_version) < Version('1.30.0')
        except InvalidVersion:
            update_onnxruntime = False
        if update_onnxruntime:
            log.warning(f'ONNX: onnxruntime={onnx_version} upgrade required')
            uninstall('onnxruntime', quiet=True)
            install(os.environ.get('ONNXRUNTIME_COMMAND', 'onnxruntime'), ignore=True)
    ts('onnx', t_start)


# check numpy version
def check_numpy():
    t_start = time.time()
    if args.skip_all or args.skip_requirements:
        return
    torch_ver = package_version('torch') or ''
    ver_match = re.match(r'^(\d+)\.(\d+)', torch_ver)
    if ver_match:
        torch_major, torch_minor = map(int, ver_match.groups())
    else:
        torch_major, torch_minor = 0, 0
    if (torch_major, torch_minor) < (2, 11):
        install('numpy==2.1.2', 'numpy', ignore=True)
        install('scipy==1.14.1', 'scipy', ignore=True)
    else:
        install('numpy==2.4.6', 'numpy', ignore=True)
        install('scipy', 'scipy', ignore=True) # cannot version-lock scipy as different versions are available for different python versions
    if installed('numexpr', quiet=True):
        install('numexpr==2.14.2', ignore=True)
    ts('numpy', t_start)


def install_cuda():
    t_start = time.time()
    log.info('CUDA: nVidia toolkit detected')
    ts('cuda', t_start)
    if args.use_nightly:
        cmd = os.environ.get('TORCH_COMMAND', '--upgrade --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu132 --extra-index-url https://download.pytorch.org/whl/nightly/cu135')
    else:
        cmd = os.environ.get('TORCH_COMMAND', 'torch==2.16.0+cu132 torchvision==0.29.2+cu132 --index-url https://download.pytorch.org/whl/cu132')
    return cmd


def install_rocm():
    torch_command = ''
    t_start = time.time()
    if args.skip_all or args.skip_requirements:
        return torch_command
    from modules import rocm
    amd_gpus = []
    try:
        amd_gpus = rocm.get_agents()
    except Exception as e:
        log.warning(f'ROCm agent enumerator failed: {e}')
    device = None
    if len(amd_gpus) == 0:
        log.warning('ROCm: no agent was found')
    else:
        log.info(f'ROCm: agents={[gpu.name for gpu in amd_gpus]}')
        if args.device_id is None:
            index = 0
            for idx, gpu in enumerate(amd_gpus):
                index = idx
                if not gpu.is_apu:
                    # although apu was found, there can be a dedicated card. do not break loop.
                    # if no dedicated card was found, apu will be used.
                    break
            os.environ.setdefault('HIP_VISIBLE_DEVICES', str(index))
            device = amd_gpus[index]
        else:
            device_id = int(args.device_id)
            if device_id < len(amd_gpus):
                device = amd_gpus[device_id]

    """
    TheRock install instructions recommend this be done prior to installing torch.
    The torch_command below also follows TheRock install instructions.
    """
    if sys.platform == "win32" and (not args.use_zluda) and (device is not None) and (device.therock is not None) and not installed("rocm") and args.use_nightly:
        check_python(supported_minors=(11, 12, 13), reason='ROCm-Windows: python==3.11/3.12/3.13 required')
        install(f"rocm[libraries,device-{device.therock}] --index-url https://nightly.repo.amd.com/rocm/whl-next/")
        rocm.refresh()
    elif sys.platform == "win32" and (not args.use_zluda) and (device is not None) and (device.therock is not None) and not installed("rocm"):
        check_python(supported_minors=(11, 12, 13), reason='ROCm-Windows: python==3.11/3.12/3.13 required')
        install(f"rocm[libraries,device-{device.therock}]==10.2.0 --index-url https://stable.repo.amd.com/rocm/whl-next/")
        rocm.refresh()

    msg = f'ROCm: version={rocm.version}'
    if device is not None:
        msg += f' agent={device} active'
    log.info(msg)

    if sys.platform == "win32":
        if args.use_zluda:
            torch_command = os.environ.get('TORCH_COMMAND', 'torch==2.7.1+cu118 torchvision==0.22.1+cu118 --index-url https://download.pytorch.org/whl/cu118')
            if args.device_id is not None:
                if os.environ.get('HIP_VISIBLE_DEVICES', None) is not None:
                    log.warning('Setting HIP_VISIBLE_DEVICES and --device-id at the same time may be mistake.')
                os.environ['HIP_VISIBLE_DEVICES'] = args.device_id
                del args.device_id

            from modules import zluda_installer
            try:
                if args.reinstall or zluda_installer.is_reinstall_needed():
                    zluda_installer.uninstall()
                zluda_installer.install()
                zluda_installer.set_default_agent(device)
            except Exception as e:
                log.error(f'Install ZLUDA: {e}')

            try:
                zluda_installer.load()
            except Exception as e:
                log.error(f'Load ZLUDA: {e}')
        else:
            if device is None:
                log.error('ROCm: no agent found - make sure that graphics driver is installed and up to date')
            elif device.therock is not None and args.use_nightly:
                torch_command = os.environ.get('TORCH_COMMAND', f"torch[device-{device.therock}] torchvision[device-{device.therock}] --index-url https://nightly.repo.amd.com/rocm/whl-next/")
            elif device.therock is not None:
                check_python(supported_minors=(11, 12, 13), reason='ROCm-Windows: python==3.11/3.12/3.13 required')
                torch_command = os.environ.get('TORCH_COMMAND', f"torch[device-{device.therock}]==2.15.0+rocm10.2.0 torchvision[device-{device.therock}]==0.29.2+rocm10.2.0 --index-url https://stable.repo.amd.com/rocm/whl-next/")
            else:
                check_python(supported_minors=(12,), reason='ROCm-Windows: python==3.12 required')
                # torch 2.8.0a0 is the last version with rocm 6.4 support
                torch_command = os.environ.get('TORCH_COMMAND', '--no-cache-dir https://repo.radeon.com/rocm/windows/rocm-rel-6.4.4/torch-2.8.0a0%2Bgitfc14c65-cp312-cp312-win_amd64.whl https://repo.radeon.com/rocm/windows/rocm-rel-6.4.4/torchvision-0.24.0a0%2Bc85f008-cp312-cp312-win_amd64.whl')

    else: # linux
        rocm_major, rocm_minor = (int(x) for x in rocm.version.split('.')) if rocm.version is not None else (0, 0)
        if args.use_nightly:
            torch_command = os.environ.get('TORCH_COMMAND', '--upgrade --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/rocm10.2')
        else:
            if (rocm.version is None) or (rocm_major > 10): # assume the latest if version check fails
                torch_command = os.environ.get('TORCH_COMMAND', 'torch==2.16.0+rocm10.2 torchvision==0.29.2+rocm10.0 --index-url https://download.pytorch.org/whl/rocm10.2')
            else:
                match rocm_major:
                    case 10: # amd skipped from 7 to 10
                        if rocm_minor > 2: # latest is 10.2
                            torch_command = os.environ.get('TORCH_COMMAND', 'torch==2.16.0+rocm10.2 torchvision==0.29.2+rocm10.0 --index-url https://download.pytorch.org/whl/rocm10.2')
                        else:
                            match rocm_minor:
                                case 2:
                                    torch_command = os.environ.get('TORCH_COMMAND', 'torch==2.16.0+rocm10.2 torchvision==0.29.2+rocm10.0 --index-url https://download.pytorch.org/whl/rocm10.2')
                                case 1:
                                    torch_command = os.environ.get('TORCH_COMMAND', 'torch==2.16.0+rocm10.1 torchvision==0.29.2+rocm10.0 --index-url https://download.pytorch.org/whl/rocm10.1')
                                case _:
                                    torch_command = os.environ.get('TORCH_COMMAND', 'torch==2.15.0+rocm10.0 torchvision==0.29.2+rocm10.0 --index-url https://download.pytorch.org/whl/rocm10.0')
                    case 7:
                        if rocm_minor > 2: # amd skipped from 7.2 to 7.14
                            torch_command = os.environ.get('TORCH_COMMAND', 'torch==2.15.0+rocm7.14 torchvision==0.29.2+rocm7.14 --index-url https://download.pytorch.org/whl/rocm7.14')
                        else:
                            match rocm_minor:
                                case 2:
                                    torch_command = os.environ.get('TORCH_COMMAND', 'torch==2.14.1+rocm7.2 torchvision==0.29.1+rocm7.2 --index-url https://download.pytorch.org/whl/rocm7.2')
                                case 1:
                                    torch_command = os.environ.get('TORCH_COMMAND', 'torch==2.13.0+rocm7.1 torchvision==0.28.0+rocm7.1 --index-url https://download.pytorch.org/whl/rocm7.1')
                                case _:
                                    torch_command = os.environ.get('TORCH_COMMAND', 'torch==2.10.0+rocm7.0 torchvision==0.25.0+rocm7.0 --index-url https://download.pytorch.org/whl/rocm7.0')
                    case 6:
                        if rocm_minor >= 4: # latest supported rocm 6.x version is 6.4
                            torch_command = os.environ.get('TORCH_COMMAND', 'torch==2.9.1+rocm6.4 torchvision==0.24.1+rocm6.4 --index-url https://download.pytorch.org/whl/rocm6.4')
                        else:
                            match rocm_minor:
                                case 3:
                                    torch_command = os.environ.get('TORCH_COMMAND', 'torch==2.9.1+rocm6.3 torchvision==0.24.1+rocm6.3 --index-url https://download.pytorch.org/whl/rocm6.3')
                                case 2:
                                    # use rocm 6.2.4 instead of 6.2 as torch==2.7.1+rocm6.2 doesn't exists
                                    torch_command = os.environ.get('TORCH_COMMAND', 'torch==2.7.1+rocm6.2.4 torchvision==0.22.1+rocm6.2.4 --index-url https://download.pytorch.org/whl/rocm6.2.4')
                                case 1:
                                    torch_command = os.environ.get('TORCH_COMMAND', 'torch==2.6.0+rocm6.1 torchvision==0.21.0+rocm6.1 --index-url https://download.pytorch.org/whl/rocm6.1')
                                case _:
                                    torch_command = os.environ.get('TORCH_COMMAND', 'torch==2.4.1+rocm6.0 torchvision==0.19.1+rocm6.0 --index-url https://download.pytorch.org/whl/rocm6.0')
                    case _:
                        # lock to 2.4.1 instead of 2.5.1 for performance reasons there are no support for torch 2.6 for rocm 6.0
                        torch_command = os.environ.get('TORCH_COMMAND', 'torch==2.4.1+rocm6.0 torchvision==0.19.1+rocm6.0 --index-url https://download.pytorch.org/whl/rocm6.0')
                        log.warning(f"ROCm: unsupported version={rocm.version} minimum supported version=6.0")

    if device is None or os.environ.get("HSA_OVERRIDE_GFX_VERSION", None) is not None:
        log.info(f'ROCm: HSA_OVERRIDE_GFX_VERSION auto config skipped: device={device} version={os.environ.get("HSA_OVERRIDE_GFX_VERSION", None)}')
    else:
        gfx_ver = device.get_gfx_version()
        if gfx_ver is not None and device.name.removeprefix("gfx") != gfx_ver.replace(".", ""):
            os.environ.setdefault('HSA_OVERRIDE_GFX_VERSION', gfx_ver)
            log.info(f'ROCm: HSA_OVERRIDE_GFX_VERSION config overridden: device={device} version={os.environ.get("HSA_OVERRIDE_GFX_VERSION", None)}')

    ts('amd', t_start)
    return torch_command


def install_ipex():
    t_start = time.time()
    args.use_ipex = True # pylint: disable=attribute-defined-outside-init
    log.info('IPEX: Intel OneAPI toolkit detected')
    if args.use_nightly:
        torch_command = os.environ.get('TORCH_COMMAND', '--upgrade --pre torch torchvision --extra-index-url https://download.pytorch.org/whl/nightly/xpu')
    else:
        torch_command = os.environ.get('TORCH_COMMAND', 'torch==2.16.0+xpu torchvision==0.29.2+xpu --extra-index-url https://download.pytorch.org/whl/xpu')

    ts('ipex', t_start)
    return torch_command


def install_openvino():
    t_start = time.time()
    log.info('Backend: OpenVINO')
    os.environ.setdefault('PYTORCH_TRACING_MODE', 'TORCHFX')
    if sys.platform == 'darwin':
        torch_command = os.environ.get('TORCH_COMMAND', 'torch==2.16.0 torchvision==0.29.2')
    else:
        torch_command = os.environ.get('TORCH_COMMAND', 'torch==2.16.0+cpu torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu')

    if not (args.skip_all or args.skip_requirements):
        install(os.environ.get('OPENVINO_COMMAND', 'openvino==2026.5.1'), 'openvino')
    ts('openvino', t_start)
    return torch_command


def install_vulkan():
    t_start = time.time()
    log.info('Backend: Vulkan')
    if sys.platform == 'darwin':
        torch_command = os.environ.get('TORCH_COMMAND', 'torch==2.16.0 torchvision==0.29.2')
    else:
        torch_command = os.environ.get('TORCH_COMMAND', 'torch==2.16.0+cpu torchvision==0.29.2+cpu --index-url https://download.pytorch.org/whl/cpu')

    if not (args.skip_all or args.skip_requirements):
        install(os.environ.get('TORCHVULKAN_COMMAND', 'torchvulkan'), 'torchvulkan', no_deps=True) # torch comes from torch_command
    ts('vulkan', t_start)
    return torch_command


def install_torch_addons():
    t_start = time.time()
    triton_command = os.environ.get('TRITON_COMMAND', None)
    if triton_command is not None and triton_command != 'skip':
        install(triton_command, 'triton', quiet=True)
    xformers_package = os.environ.get('XFORMERS_PACKAGE', '--pre xformers') if opts.get('cross_attention_optimization', '') == 'xFormers' or args.use_xformers else 'none'
    if 'xformers' in xformers_package:
        try:
            install(xformers_package, ignore=True, no_deps=True)
        except Exception as e:
            log.debug(f'xFormers cannot install: {e}')
    elif not args.experimental and not args.use_xformers and opts.get('cross_attention_optimization', '') != 'xFormers':
        uninstall('xformers')
    if opts.get('cuda_compile_backend', '') == 'hidet':
        install('hidet', 'hidet')
    if opts.get('cuda_compile_backend', '') == 'deep-cache':
        install('DeepCache')
    if opts.get('cuda_compile_backend', '') == 'olive-ai':
        install('olive-ai')
    if not args.experimental:
        uninstall('wandb', quiet=True)
        uninstall('pynvml', quiet=True)
    ts('addons', t_start)


# check cudnn
def check_cudnn():
    import site
    site_packages = site.getsitepackages()
    cuda_path = os.environ.get('CUDA_PATH', '')
    if cuda_path == '':
        for site_package in site_packages:
            folder = os.path.join(site_package, 'nvidia', 'cudnn', 'lib')
            if os.path.exists(folder) and folder not in cuda_path:
                cuda_path = f"{cuda_path}:{folder}"
                if cuda_path.startswith(':'):
                    cuda_path = cuda_path[1:]
                os.environ['CUDA_PATH'] = cuda_path


def get_cuda_arch(capability):
    major, minor = capability
    if torch_info.get('cuda', None) is not None:
        mapping = {
            12: "Blackwell",
            10: "Blackwell",
            9: "Hopper",
            8: "Ada Lovelace" if minor == 9 else "Ampere",
            7: "Turing" if minor == 5 else "Volta",
            6: "Pascal",
            5: "Maxwell",
            4: "Kepler",
            3: "Kepler",
            2: "Fermi",
        }
        name = mapping.get(major, "")
    elif torch_info.get('rocm', None) is not None:
        mapping = {
            (8, 0): "GCN",
            (9, 0): "Vega",
            (9, 4): "Vega",
            (9, 6): "Vega",
            (10, 1): "RDNA1",
            (10, 3): "RDNA2",
            (11, 0): "RDNA3",
            (11, 5): "CDNA3",
        }
        name = mapping.get((major, minor), "")
    else:
        name = ''
    return f"{major}.{minor} {name}"


# check torch version
def check_torch():
    log.info('Torch: verifying installation')
    t_start = time.time()
    if args.skip_torch:
        log.info('Torch: skip tests')
        return
    pr = None
    if args.profile:
        pr = cProfile.Profile()
        pr.enable()
    allow_cuda = not (args.use_rocm or args.use_ipex or args.use_openvino or args.use_vulkan)
    allow_rocm = not (args.use_cuda or args.use_ipex or args.use_openvino or args.use_vulkan)
    allow_ipex = not (args.use_cuda or args.use_rocm or args.use_openvino or args.use_vulkan)
    allow_openvino = not (args.use_cuda or args.use_rocm or args.use_ipex or args.use_vulkan)
    log.debug(f'Torch overrides: cuda={args.use_cuda} rocm={args.use_rocm} ipex={args.use_ipex} openvino={args.use_openvino} zluda={args.use_zluda} vulkan={args.use_vulkan}')
    # log.debug(f'Torch allowed: cuda={allow_cuda} rocm={allow_rocm} ipex={allow_ipex} openvino={allow_openvino}')
    torch_command = os.environ.get('TORCH_COMMAND', '')

    if sys.platform != 'win32':
        if args.use_zluda:
            log.error('ZLUDA is only supported on Windows')

    if torch_command != '':
        is_cuda_available = False
        is_ipex_available = False
        is_rocm_available = False
    else:
        is_cuda_available = allow_cuda and (args.use_cuda or shutil.which('nvidia-smi') is not None or os.path.exists(os.path.join(os.environ.get('SystemRoot') or r'C:\Windows', 'System32', 'nvidia-smi.exe')))
        is_ipex_available = allow_ipex and (args.use_ipex or shutil.which('sycl-ls') is not None or shutil.which('sycl-ls.exe') is not None or os.environ.get('ONEAPI_ROOT') is not None or os.path.exists('/opt/intel/oneapi') or os.path.exists("C:/Program Files (x86)/Intel/oneAPI") or os.path.exists("C:/oneAPI") or os.path.exists("C:/Program Files/Intel/Intel Graphics Software"))
        is_rocm_available = False

        if not is_cuda_available and not is_ipex_available and allow_rocm:
            from modules import rocm
            is_rocm_available = allow_rocm and (args.use_rocm or args.use_zluda or rocm.is_installed) # late eval to avoid unnecessary import

        # first prioritize use-flags
        if is_cuda_available and args.use_cuda:
            torch_command = install_cuda()
        elif is_rocm_available and (args.use_rocm or args.use_zluda):
            torch_command = install_rocm()
        elif allow_ipex and args.use_ipex:
            torch_command = install_ipex()
        elif allow_openvino and args.use_openvino:
            torch_command = install_openvino()
        elif args.use_vulkan:
            torch_command = install_vulkan()
        # then try auto-detect
        elif is_cuda_available:
            torch_command = install_cuda()
        elif is_rocm_available:
            torch_command = install_rocm()
        elif is_ipex_available:
            torch_command = install_ipex()
        else:
            if sys.platform == 'darwin':
                torch_command = os.environ.get('TORCH_COMMAND', 'torch torchvision')
            else:
                log.warning('Torch: CPU-only version installed')
                torch_command = os.environ.get('TORCH_COMMAND', 'torch torchvision')

    if args.version:
        return

    if 'torch' in torch_command:
        if not installed('torch') or args.reinstall:
            log.info(f'Install: package="torch" cmd="{torch_command}" download and install in progress... ')
            install('--upgrade pip', 'pip', reinstall=args.reinstall) # pytorch rocm is too large for older pip
            install(torch_command, 'torch torchvision', quiet=False)

    try:
        try:
            # import torch pulls torch.distributed immediately which is slow and unnecessary
            from torch.distributed.tensor._ops import single_dim_strategy
            single_dim_strategy._resolve_foreach_elementwise_overload = lambda *a, **kw: None # pylint: disable=protected-access
        except Exception:
            pass
        import torch
        try:
            import intel_extension_for_pytorch as ipex # pylint: disable=import-error, unused-import
            log.info(f'Torch backend: type=IPEX version={ipex.__version__}')
        except Exception:
            pass
        torch_info.set(version=torch.__version__)
        if 'cpu' in torch.__version__:
            try:
                if is_cuda_available:
                    if args.use_cuda:
                        log.warning(f'Torch: version="{torch.__version__}" CPU version installed and CUDA is selected - reinstalling')
                        install(torch_command, 'torch torchvision', quiet=True, reinstall=True, force=True) # foce reinstall
                    else:
                        log.warning(f'Torch: version="{torch.__version__}" CPU version installed and CUDA is available - consider reinstalling')
                elif is_rocm_available:
                    if args.use_rocm:
                        log.warning(f'Torch: version="{torch.__version__}" CPU version installed and ROCm is selected - reinstalling')
                        install(torch_command, 'torch torchvision', quiet=True, reinstall=True, force=True) # foce reinstall
                    else:
                        log.warning(f'Torch: version="{torch.__version__}" CPU version installed and ROCm is available - consider reinstalling')
                if args.use_openvino:
                    torch_info.set(type='openvino')
                else:
                    torch_info.set(type='cpu')
            except Exception as e:
                log.error(f'Torch: type=cpu {e}')
        elif '+rocm' in torch.__version__:
            if not torch.cuda.is_available():
                log.warning(f'Torch: version="{torch.__version__}" ROCm version installed but GPU acceleration is not available')
        elif '+cu' in torch.__version__:
            if not torch.cuda.is_available():
                log.warning(f'Torch: version="{torch.__version__}" CUDA version installed but GPU acceleration is not available')
        elif '+xpu' in torch.__version__:
            if not torch.xpu.is_available():
                log.warning(f'Torch: version="{torch.__version__}" XPU version installed but GPU acceleration is not available')

        if hasattr(torch, "xpu") and torch.xpu.is_available() and allow_ipex:
            try:
                if shutil.which('icpx') is not None:
                    log.info(f'{os.popen("icpx --version").read().rstrip()}')
                torch_info.set(type='xpu')
                for device in range(torch.xpu.device_count()):
                    props = torch.xpu.get_device_properties(device)
                    gpu = {
                        'gpu': torch.xpu.get_device_name(device),
                        'platform': props.platform_name,
                        'driver': props.driver_version,
                        'vram': round(props.total_memory / 1024 / 1024),
                        'units': props.max_compute_units,
                    }
                    log.info(f'Torch detected: {gpu}')
                    gpu_info.append(gpu)
            except Exception as e:
                log.error(f'Torch: type=xpu {e}')

        if torch.cuda.is_available() and (allow_cuda or allow_rocm):
            try:
                if args.use_zluda:
                    torch_info.set(type="zluda", cuda=torch.version.cuda)
                elif torch.version.cuda and allow_cuda:
                    torch_info.set(type='cuda', cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else 'N/A')
                elif torch.version.hip and allow_rocm:
                    torch_info.set(type='rocm', hip=torch.version.hip)
                else:
                    log.warning('Torch backend: cannot detect type')
                for device in range(torch.cuda.device_count()):
                    props = torch.cuda.get_device_properties(device)
                    available, _total = torch.cuda.mem_get_info(device)
                    gpu = {
                        'gpu': torch.cuda.get_device_name(device),
                        'vram': round(props.total_memory / 1024 / 1024),
                        'available': round(available / 1024 / 1024),
                        'arch': get_cuda_arch(torch.cuda.get_device_capability(device)),
                        'cores': props.multi_processor_count,
                    }
                    gpu_info.append(gpu)
                    log.info(f'Torch detected: {gpu}')
            except Exception as e:
                log.error(f'Torch: type=cuda/rocm {e}')

        if args.use_vulkan:
            try:
                import torchvulkan # registers the vulkan device
                if torchvulkan.is_available():
                    torch_info.set(type='vulkan', torchvulkan=torchvulkan.__version__)
                    for device in range(torchvulkan.device_count()):
                        props = torchvulkan.get_device_properties(device)
                        gpu = {
                            'gpu': props.name,
                            'vram': round(props.total_memory / 1024 / 1024),
                            'api': props.api_version,
                        }
                        gpu_info.append(gpu)
                        log.info(f'Torch detected: {gpu}')
                else:
                    log.warning('Torch: Vulkan is selected but torchvulkan found no Vulkan device')
            except Exception as e:
                log.error(f'Torch: type=vulkan {e}')

        if hasattr(torch, "accelerator") and torch.accelerator.is_available():
            try:
                _index = torch.accelerator.current_device_index()
                _count = torch.accelerator.device_count()
                _current = torch.accelerator.current_accelerator()
                torch_info.set(accelerator=str(_current))
            except Exception as e:
                log.error(f'Torch: type=accelerator {e}')
                torch_info.set(accelerator=False)
        else:
            torch_info.set(accelerator=False)
        log.info(f"Torch backend: {torch_info}")

    except Exception as e:
        log.error(f'Torch cannot load: {e}')
        if not args.ignore:
            sys.exit(1)

    if is_rocm_available:
        from modules import rocm
        rocm.postinstall()
    if not args.skip_all:
        install_torch_addons()
    check_cudnn()
    if args.profile and pr:
        pr.disable()
        print_profile(pr, 'Torch')
    ts('torch', t_start)


# check modified files
def check_modified_files():
    t_start = time.time()
    if args.quick:
        return
    if args.skip_git:
        return
    try:
        res = git('status --porcelain')
        files = [x[2:].strip() for x in res.split('\n')]
        files = [x for x in files if len(x) > 0 and (not x.startswith('extensions')) and (not x.startswith('wiki')) and (not x.endswith('.json')) and ('.log' not in x)]
        deleted = [x for x in files if not os.path.exists(x)]
        if len(deleted) > 0:
            log.warning(f'Deleted files: {deleted}')
        modified = [x for x in files if os.path.exists(x) and not os.path.isdir(x)]
        if len(modified) > 0:
            log.warning(f'Modified files: {modified}')
    except Exception:
        pass
    ts('files', t_start)


# run extension installer
def run_extension_installer(folder):
    path_installer = os.path.realpath(os.path.join(folder, "install.py"))
    if not os.path.isfile(path_installer):
        return
    try:
        is_builtin = 'extensions-builtin' in folder
        log.debug(f'Extension installer: builtin={is_builtin} file="{path_installer}"')
        if is_builtin:
            module_spec = importlib.util.spec_from_file_location(os.path.basename(folder), path_installer)
            module = importlib.util.module_from_spec(module_spec)
            module_spec.loader.exec_module(module)
        else:
            env = os.environ.copy()
            env['PYTHONPATH'] = os.path.abspath(".")
            if os.environ.get('PYTHONPATH', None) is not None:
                separator = ';' if sys.platform == 'win32' else ':'
                env['PYTHONPATH'] += separator + os.environ.get('PYTHONPATH', '')
            result, txt = run([sys.executable, path_installer], env=env, cwd=folder)
            debug(f'Extension installer: file="{path_installer}" {result.stdout}')
            if result.returncode != 0:
                errors.append(f'ext: {os.path.basename(folder)}')
                log.error(f'Extension installer error: {path_installer}')
                log.debug(txt)
    except Exception as e:
        log.error(f'Extension installer exception: {e}')


# get list of all enabled extensions
def list_extensions_folder(folder, quiet=False):
    disabled_extensions_all = opts.get('disable_all_extensions', 'none')
    if disabled_extensions_all != 'none':
        return []
    disabled_extensions = opts.get('disabled_extensions', [])
    enabled_extensions = [x for x in os.listdir(folder) if os.path.isdir(os.path.join(folder, x)) and x not in disabled_extensions and not x.startswith('.')]
    if not quiet:
        log.info(f'Extensions: path="{folder}" available={enabled_extensions}')
    return enabled_extensions


# run installer for each installed and enabled extension and optionally update them
def install_extensions(force=False):
    disable_diffusers = [
        'sd-webui-controlnet',
        'multidiffusion-upscaler-for-automatic1111',
        'a1111-sd-webui-lycoris',
        'sd-webui-animatediff',
    ]
    disable_obsolete = [
        'Lora',
        'stable-diffusion-webui-rembg',
        'sd-extension-framepack',
        'sd-extension-nudenet',
        'sd-extension-promptgen',
        'sd-extension-system-info',
    ]
    pr = None
    if args.profile:
        pr = cProfile.Profile()
        pr.enable()
    pkgs = [f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions()]
    log.debug(f'Installed packages: {len(pkgs)}')
    from modules.paths import extensions_builtin_dir, extensions_dir
    extensions_duplicates = []
    extensions_enabled = []
    extensions_disabled = [e.lower() for e in opts.get('disabled_extensions', [])]
    for ext in disable_diffusers:
        if ext.lower() not in opts.get('disabled_extensions', []):
            extensions_disabled.append(ext)
    for ext in disable_obsolete:
        if ext.lower() not in opts.get('disabled_extensions', []):
            extensions_disabled.append(ext)
    extension_folders = [extensions_builtin_dir] if args.safe else [extensions_builtin_dir, extensions_dir]
    res = []
    for folder in extension_folders:
        if not os.path.isdir(folder):
            continue
        extensions = list_extensions_folder(folder, quiet=True)
        log.debug(f'Extensions all: {extensions}')
        for ext in extensions:
            if os.path.basename(ext).lower() in extensions_disabled:
                continue
            t_start = time.time()
            if ext in extensions_enabled:
                extensions_duplicates.append(ext)
                continue
            extensions_enabled.append(ext)
            if args.upgrade or force:
                try:
                    res.append(update(os.path.join(folder, ext)))
                except Exception:
                    res.append(f'Extension update error: {os.path.join(folder, ext)}')
                    log.error(f'Extension update error: {os.path.join(folder, ext)}')
            if not args.skip_extensions:
                commit = extensions_commit.get(os.path.basename(ext), None)
                if commit is not None:
                    log.debug(f'Extension force: name="{ext}" commit={commit}')
                    res.append(git(f'checkout {commit}', os.path.join(folder, ext)))
                run_extension_installer(os.path.join(folder, ext))
            try:
                updated = [f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions()]
                diff = [x for x in updated if x not in pkgs]
                pkgs = updated
                if len(diff) > 0:
                    log.info(f'Extension installed packages: {ext} {diff}')
            except Exception as e:
                log.error(f'Extension installed unknown package: {e}')
            ts(ext, t_start)
    log.info(f'Extensions enabled: {extensions_enabled}')
    if len(extensions_duplicates) > 0:
        log.warning(f'Extensions duplicates: {extensions_duplicates}')
    if args.profile and pr:
        pr.disable()
        print_profile(pr, 'Extensions')
    # ts('extensions', t_start)
    return '\n'.join(res)


# initialize and optionally update submodules
def install_submodules(force=True):
    t_start = time.time()
    pr = None
    if args.profile:
        pr = cProfile.Profile()
        pr.enable()
    log.info('Verifying submodules')
    txt = git('submodule')
    # log.debug(f'Submodules list: {txt}')
    if force and 'no submodule mapping found' in txt and 'extension-builtin' not in txt:
        txt = git('submodule')
        git_reset()
        log.info('Continuing setup')
    git('submodule --quiet sync --recursive')
    git('submodule --quiet update --init --recursive')
    submodules = txt.splitlines()
    res = []
    for submodule in submodules:
        try:
            parts = submodule.split()
            if len(parts) < 2:
                continue
            name = parts[1].strip()
            if args.upgrade:
                res.append(update(name))
            else:
                branch(name)
        except Exception:
            log.error(f'Submodule update error: {submodule}')
    setup_logging()
    if args.profile and pr:
        pr.disable()
        print_profile(pr, 'Submodule')
    ts('submodules', t_start)
    return '\n'.join(res)


def reload(package, desired=None):
    loaded = package in sys.modules
    if not loaded:
        return
    current = sys.modules[package].__version__ if hasattr(sys.modules[package], "__version__") else None
    if desired is not None and current == desired:
        return
    modules = [m for m in sys.modules if m.startswith(package)]
    for m in modules:
        del sys.modules[m]
    sys.modules[package] = importlib.import_module(package)
    importlib.reload(sys.modules[package])
    log.debug(f'Reload: package={package} version={sys.modules[package].__version__ if hasattr(sys.modules[package], "__version__") else "N/A"}')


def install_gradio():
    # pip install gradio==3.43.2 installs:
    # aiofiles-23.2.1 altair-5.5.0 annotated-types-0.7.0 anyio-4.9.0 attrs-25.3.0 certifi-2025.6.15 charset_normalizer-3.4.2 click-8.2.1 contourpy-1.3.2 cycler-0.12.1 fastapi-0.115.14 ffmpy-0.6.0 filelock-3.18.0 fonttools-4.58.4 fsspec-2025.5.1 gradio-3.43.2 gradio-client-0.5.0 h11-0.16.0 hf-xet-1.1.5 httpcore-1.0.9 httpx-0.28.1 huggingface-hub-0.33.1 idna-3.10 importlib-resources-6.5.2 jinja2-3.1.6 jsonschema-4.24.0 jsonschema-specifications-2025.4.1 kiwisolver-1.4.8 markupsafe-2.1.5 matplotlib-3.10.3 narwhals-1.45.0 numpy-1.26.4 orjson-3.10.18 packaging-25.0 pandas-2.3.0 pillow-10.4.0 pydantic-2.11.7 pydantic-core-2.33.2 pydub-0.25.1 pyparsing-3.2.3 python-dateutil-2.9.0.post0 python-multipart-0.0.20 pytz-2025.2 pyyaml-6.0.2 referencing-0.36.2 requests-2.32.4 rpds-py-0.25.1 semantic-version-2.10.0 six-1.17.0 sniffio-1.3.1 starlette-0.46.2 tqdm-4.67.1 typing-extensions-4.14.0 typing-inspection-0.4.1 tzdata-2025.2 urllib3-2.5.0 uvicorn-0.35.0 websockets-11.0.3
    if installed('gradio', quiet=True):
        return
    install('gradio==3.43.2', no_deps=True)
    install('gradio-client==0.5.0', no_deps=True, quiet=True)
    pkgs = ['fastapi', 'websockets', 'aiofiles', 'ffmpy', 'pydub', 'uvicorn', 'semantic-version', 'altair', 'python-multipart', 'matplotlib', 'importlib-resources']
    for pkg in pkgs:
        if not installed(pkg, quiet=True):
            install(pkg, quiet=True)


def install_compel():
    if installed('compel', quiet=True):
        return
    install("compel==2.4.0", no_deps=True)


def install_pydantic():
    install('pydantic==2.14.4', ignore=True, quiet=True)
    reload('pydantic', '2.14.4')


def install_opencv():
    install('opencv-python==4.14.0.94', ignore=True, quiet=True)
    install('opencv-python-headless==4.14.0.94', ignore=True, quiet=True)
    install('opencv-contrib-python==4.14.0.94', ignore=True, quiet=True)
    install('opencv-contrib-python-headless==4.14.0.94', ignore=True, quiet=True)


def install_insightface():
    install('insightfacex==0.7.4', 'insightfacex', ignore=True, quiet=True)
    uninstall('albumentations', quiet=True)
    install('albumentationsx', quiet=True)
    install('facexlib==0.3.0', no_deps=True)
    install_pydantic()


def install_build():
    t_start = time.time()
    log.info('Installing build requirements...')
    install('cmake==4.5.1', ignore=True, quiet=True)
    install('ninja==1.13.2', ignore=True, quiet=True)
    install('pathspec==1.1.1', ignore=True, quiet=True)
    install('Cython==3.3.2', ignore=True, quiet=True)
    # if python 3.13 or higher install the following build requirements
    if int(sys.version_info.minor) >= 13:
        install('scikit-build-core==1.1.2', ignore=True, quiet=True)
        # poetry-core is the build backend for the IP-Adapter git+ install below, which needs --no-build-isolation on 3.13+
        install('poetry-core==2.5.0', ignore=True, quiet=True)
    if int(sys.version_info.minor) >= 15:
        install('meson-python==0.22.1', ignore=True, quiet=True)
        install('meson==1.12.1', ignore=True, quiet=True)
    # install('maturin==1.16.0', ignore=True, quiet=True)
    ts('build', t_start)


def install_optional():
    t_start = time.time()
    log.info('Installing optional requirements...')
    install('beautifulsoup4==4.15.0', ignore=True, quiet=True)
    install('clean-fid==0.1.35', ignore=True, quiet=True)
    install('clip_interrogator==0.6.0', ignore=True, quiet=True)
    install('gguf==0.19.0', ignore=True, quiet=True)
    install('hf_transfer==0.1.9', ignore=True, quiet=True)
    install('nvidia-ml-py==13.615.71', ignore=True, quiet=True)
    install('ultralytics==8.4.67', ignore=True, quiet=True)
    install('open-clip-torch==4.3.0', no_deps=True, quiet=True)
    install('runai_model_streamer==0.18.1', ignore=True, quiet=True)
    install('facexlib==0.3.0', ignore=True, quiet=True)
    install('omegaconf==2.4.0', ignore=True, quiet=True)
    install('antlr4-python3-runtime==4.13.2', ignore=True, quiet=True)
    install('imagecodecs==2026.11.11', ignore=True, quiet=True)
    if int(sys.version_info.minor) >= 13:
        # uv builds with a stale overlay under 3.13 without --no-build-isolation, so poetry-core must be pre-installed (see install_build)
        install('git+https://github.com/tencent-ailab/IP-Adapter.git', 'ip_adapter', ignore=True, quiet=True, no_build_isolation=True)
    else:
        install('git+https://github.com/tencent-ailab/IP-Adapter.git', 'ip_adapter', ignore=True, quiet=True)
    # install('git+https://github.com/openai/CLIP.git', 'clip', quiet=True, no_build_isolation=True)
    ts('optional', t_start)


def validate_requirements():
    with open('requirements.txt', encoding='utf8') as f:
        lines = [line.strip() for line in f.readlines() if line.strip() != '' and not line.startswith('#') and line is not None]
        for line in lines:
            if not installed(line, quiet=True) or args.reinstall:
                if args.reinstall:
                    log.trace(f'Install: package="{line}" reinstall')
                # reinstall only the listed package - dependencies were handled by the bulk pass above and
                # force-reinstalling them would replace the backend torch build with a cpu one from pypi
                _res = install(line, reinstall=args.reinstall, no_deps=args.reinstall)


def install_requirements():
    t_start = time.time()
    if args.skip_requirements and not args.requirements:
        return
    pr = None
    if args.profile:
        pr = cProfile.Profile()
        pr.enable()
    if int(sys.version_info.minor) >= 13:
        install('audioop-lts')
    if not installed('diffusers', quiet=True) or args.reinstall: # diffusers are not installed, so run initial installation
        global quick_allowed # pylint: disable=global-statement
        quick_allowed = False
        log.info('Install requirements: this may take a while...')
        pip('install -r requirements.txt')
    else:
        validate_requirements()
    log.info('Install: verifying requirements')
    if args.new:
        log.debug('Install: flag=new')
    install_build()
    install_compel()
    install_pydantic()
    install_opencv()
    if args.optional:
        install_optional()
    validate_requirements()
    if args.profile and pr:
        pr.disable()
        print_profile(pr, 'Requirements')
    ts('requirements', t_start)


# intel/llvm#22853: persistent cache crashes on first JIT with intel-sycl-rt<2026.3.0
def set_sycl_cache():
    if 'SYCL_CACHE_PERSISTENT' in os.environ:
        return
    sycl_rt = package_version('intel-sycl-rt')
    persistent = True
    if sycl_rt is not None:
        try:
            from packaging.version import Version
            persistent = Version(sycl_rt) >= Version('2026.3.0')
        except Exception:
            pass
    os.environ['SYCL_CACHE_PERSISTENT'] = '1' if persistent else '0'
    if not persistent:
        log.warning(f'XPU: intel-sycl-rt detected={sycl_rt} required=2026.3.0 persistent cache disabled')


# set environment variables controlling the behavior of various libraries
def set_environment():
    log.debug('Setting environment tuning')
    from modules.logger import console
    log.debug(f'Console: terminal={console.is_terminal} width={console.width} height={console.height} color={console.color_system} legacy={console.legacy_windows}')
    os.environ.setdefault('ACCELERATE', 'True')
    os.environ.setdefault('ATTN_PRECISION', 'fp16')
    os.environ.setdefault('ClDeviceGlobalMemSizeAvailablePercent', '100')
    os.environ.setdefault('CUDA_AUTO_BOOST', '1')
    os.environ.setdefault('CUDA_CACHE_DISABLE', '0')
    os.environ.setdefault('CUDA_DEVICE_DEFAULT_PERSISTING_L2_CACHE_PERCENTAGE_LIMIT', '0')
    os.environ.setdefault('CUDA_LAUNCH_BLOCKING', '0')
    os.environ.setdefault('CUDA_MODULE_LOADING', 'LAZY')
    os.environ.setdefault('DO_NOT_TRACK', '1')
    os.environ.setdefault('FORCE_CUDA', '1')
    os.environ.setdefault('DIFFUSERS_TRUST_REMOTE_KERNELS', 'true')
    os.environ.setdefault('GRADIO_ANALYTICS_ENABLED', 'False')
    os.environ.setdefault('K_DIFFUSION_USE_COMPILE', '0')
    os.environ.setdefault('KINETO_LOG_LEVEL', '3')
    os.environ.setdefault('NEOReadDebugKeys', '1')
    os.environ.setdefault('NUMEXPR_MAX_THREADS', '16')
    os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
    os.environ.setdefault('PYTORCH_ENABLE_XPU_FALLBACK', '1')
    os.environ.setdefault('RUNAI_STREAMER_CHUNK_BYTESIZE', '2097152')
    os.environ.setdefault('RUNAI_STREAMER_LOG_LEVEL', 'DEBUG' if os.environ.get('SD_LOAD_DEBUG') else 'WARNING')
    os.environ.setdefault('RUNAI_STREAMER_MEMORY_LIMIT', '-1')
    os.environ.setdefault('SAFETENSORS_FAST_GPU', '1')
    set_sycl_cache()
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
    os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', '0')
    os.environ.setdefault('TORCH_CUDNN_V8_API_ENABLED', '1')
    os.environ.setdefault('TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD', '1')
    os.environ.setdefault('TRITON_DEFAULT_FP_FUSION', '1')
    os.environ.setdefault('MIOPEN_FIND_MODE', '2')
    os.environ.setdefault('UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS', '1')
    os.environ.setdefault('USE_TORCH', '1')
    os.environ.setdefault('UV_CONSTRAINT', 'constraints.txt')
    os.environ.setdefault('UV_INDEX_STRATEGY', 'unsafe-any-match')
    os.environ.setdefault('UV_NO_BUILD_ISOLATION', '1')
    os.environ.setdefault('UVICORN_TIMEOUT_KEEP_ALIVE', '60')
    # duplicate here since hf_init cannot be called before loader
    os.environ.setdefault('HF_HUB_DISABLE_EXPERIMENTAL_WARNING', '1')
    os.environ.setdefault('HF_HUB_DISABLE_IMPLICIT_TOKEN', '1')
    os.environ.setdefault('HF_HUB_DISABLE_SYMLINKS_WARNING', '1')
    os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')
    os.environ.setdefault('HF_HUB_VERBOSITY', 'warning')
    os.environ.setdefault('HF_HUB_DOWNLOAD_TIMEOUT', '60')
    os.environ.setdefault('HF_HUB_ETAG_TIMEOUT', '10')
    if opts.get("torch_expandable_segments", False):
        allocator = 'expandable_segments:True' # with the gc threshold and max split size added, large VAE decodes fail with out-of-memory and then a caching allocator assert
    else:
        allocator = f'garbage_collection_threshold:{opts.get("torch_gc_threshold", 80)/100:0.2f},max_split_size_mb:512'
    if opts.get("torch_malloc", "native") == 'cudaMallocAsync':
        allocator += ',backend:cudaMallocAsync'
    os.environ.setdefault('PYTORCH_ALLOC_CONF', allocator)
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', allocator)
    os.environ.setdefault('PYTORCH_HIP_ALLOC_CONF', allocator)
    log.debug(f'Torch allocator: "{allocator}"')


def check_extensions():
    newest_all = os.path.getmtime('requirements.txt')
    from modules.paths import extensions_builtin_dir, extensions_dir
    extension_folders = [extensions_builtin_dir] if args.safe else [extensions_builtin_dir, extensions_dir]
    disabled_extensions_all = opts.get('disable_all_extensions', 'none')
    if disabled_extensions_all != 'none':
        log.info(f'Extensions: disabled={disabled_extensions_all}')
    else:
        log.info(f'Extensions: disabled={opts.get("disabled_extensions", [])}')
    for folder in extension_folders:
        if not os.path.isdir(folder):
            continue
        extensions = list_extensions_folder(folder)
        for ext in extensions:
            newest = 0
            extension_dir = os.path.join(folder, ext)
            if not os.path.isdir(extension_dir):
                log.debug(f'Extension listed as installed but folder missing: {extension_dir}')
                continue
            for f in os.listdir(extension_dir):
                if '.json' in f or '.csv' in f or '__pycache__' in f:
                    continue
                mtime = os.path.getmtime(os.path.join(extension_dir, f))
                newest = max(newest, mtime)
            newest_all = max(newest_all, newest)
            # log.debug(f'Extension version: {time.ctime(newest)} {folder}{os.path.sep}{ext}')
    return round(newest_all)


def get_version(force=False):
    t_start = time.time()
    if (version is None) or (version.get('branch', 'unknown') == 'unknown') or force:
        try:
            subprocess.run('git config log.showsignature false', capture_output=True, shell=True, check=True)
        except Exception:
            pass

        try:
            ver = run('git', 'log --pretty=format:"%h %ad" -1 --date=short', check=True)[0].stdout.strip() or '  '
            commit, updated = ver.split(' ')
            version['commit'], version['updated'] = commit, updated
        except Exception as e:
            log.warning(f'Version: where=commit {e}')

        try:
            origin = run('git', 'remote get-url origin', check=True)[0].stdout.strip()
            branch_name = run('git', 'rev-parse --abbrev-ref HEAD', check=True)[0].stdout.strip()
            # normalize ssh remotes (git@host:owner/repo) and ssh-protocol remotes
            # (ssh://git@host/owner/repo) to the canonical https form so downstream
            # url parsers don't have to special-case each remote shape
            if origin.startswith('git@'):
                host, _, path = origin.partition(':')
                origin = f'https://{host[4:]}/{path}'
            elif origin.startswith('ssh://'):
                origin = 'https://' + origin[len('ssh://'):].split('@', 1)[-1]
            origin = origin.removesuffix('.git')
            version['url'] = origin + '/tree/' + branch_name
            version['branch'] = branch_name
            if version['branch'] == 'HEAD':
                log.warning('Version: detached state detected')
        except Exception as e:
            log.warning(f'Version: where=branch {e}')

        try:
            if os.path.exists('extensions-builtin/sdnext-modernui'):
                branch_ui, commit_ui = git_branch_commit('extensions-builtin/sdnext-modernui')
                version['ui'] = ('dev' if 'dev' in branch_ui else 'main') + '@' + commit_ui[:8]
            else:
                version['ui'] = 'unavailable'
        except Exception as e:
            log.warning(f'Version: where=modernui {e}')
            version['ui'] = 'unknown'

        try:
            if os.environ.get('SD_KANVAS_DISABLE', None) is not None:
                version['kanvas'] = 'disabled'
            elif os.path.exists('extensions-builtin/sdnext-kanvas'):
                branch_kanvas, commit_kanvas = git_branch_commit('extensions-builtin/sdnext-kanvas')
                version['kanvas'] = ('dev' if 'dev' in branch_kanvas else 'main') + '@' + commit_kanvas[:8]
            else:
                version['kanvas'] = 'unavailable'
        except Exception as e:
            log.warning(f'Version: where=kanvas {e}')
            version['kanvas'] = 'unknown'

        try:
            if os.path.exists('extensions-builtin/sdnq'):
                branch_sdnq, commit_sdnq = git_branch_commit('extensions-builtin/sdnq')
                version['sdnq'] = ('dev' if 'dev' in branch_sdnq else 'main') + '@' + commit_sdnq[:8]
            else:
                version['sdnq'] = 'unavailable'
        except Exception as e:
            log.warning(f'Version: where=sdnq {e}')
            version['sdnq'] = 'unknown'

    ts('version', t_start)
    return version


def check_ui(ver):
    def same(ver):
        core = ver['branch'] if ver is not None and 'branch' in ver else 'unknown'
        ui = ver['ui'] if ver is not None and 'ui' in ver else 'unknown'
        ui = ui.split('@')[0] if '@' in ui else ui
        return (core == ui) or (core == 'master' and ui == 'main') or (core == 'dev' and ui == 'dev') or (core == 'HEAD')

    if 'vladmandic/sdnext' not in ver.get('url', ''):
        return
    t_start = time.time()
    if not same(ver):
        log.debug(f'Branch mismatch: module=ModernUI {ver}')
        try:
            if 'dev' in ver['branch']:
                target = 'dev'
            elif 'main' in ver['branch'] or 'master' in ver['branch']:
                target = 'main'
            else:
                target =None
            if target:
                git('checkout ' + target, folder='extensions-builtin/sdnext-modernui', ignore=True, optional=True)
                ver = get_version(force=True)
                log.debug(f'Branch sync: {ver}')
        except Exception as e:
            log.debug(f'Branch switch: {e}')
    ts('ui', t_start)


def check_kanvas(ver):
    def same(ver):
        core = ver['branch'] if ver is not None and 'branch' in ver else 'unknown'
        kanvas = ver['kanvas'] if ver is not None and 'kanvas' in ver else 'unknown'
        kanvas = kanvas.split('@')[0] if '@' in kanvas else kanvas
        return (core == kanvas) or (core == 'master' and kanvas == 'main') or (core == 'dev' and kanvas == 'dev') or (core == 'HEAD')

    if 'vladmandic/sdnext' not in ver.get('url', ''):
        return
    t_start = time.time()
    if not same(ver):
        log.debug(f'Branch mismatch: module=Kanvas {ver}')
        try:
            if 'dev' in ver['branch']:
                target = 'dev'
            elif 'main' in ver['branch'] or 'master' in ver['branch']:
                target = 'main'
            else:
                target =None
            if target:
                git('checkout ' + target, folder='extensions-builtin/sdnext-kanvas', ignore=True, optional=True)
                ver = get_version(force=True)
                log.debug(f'Branch sync: {ver}')
        except Exception as e:
            log.debug(f'Branch switch: {e}')
    ts('kanvas', t_start)


def check_venv():
    def try_relpath(p):
        try:
            return os.path.relpath(p)
        except ValueError:
            return p

    t_start = time.time()
    import site
    pkg_path = [try_relpath(p) for p in site.getsitepackages() if os.path.exists(p)]
    log.debug(f'Packages: prefix={try_relpath(sys.prefix)} site={pkg_path}')
    if args.uv:
        uv_info()
    for p in pkg_path:
        invalid = []
        for f in os.listdir(p):
            if f.startswith('~'):
                invalid.append(f)
        if len(invalid) > 0:
            log.warning(f'Packages: site="{p}" invalid={invalid} removing')
        for f in invalid:
            fn = os.path.join(p, f)
            try:
                if os.path.isdir(fn):
                    shutil.rmtree(fn)
                elif os.path.isfile(fn):
                    os.unlink(fn)
            except Exception as e:
                log.error(f'Packages: site={p} invalid={f} error={e}')
    ts('venv', t_start)


# check version of the main repo and optionally upgrade it
def check_version(reset=True): # pylint: disable=unused-argument
    if opts.get('offline_mode', False):
        log.warning('Offline mode enabled')
        args.skip_git = True # pylint: disable=attribute-defined-outside-init
        args.skip_all = True # pylint: disable=attribute-defined-outside-init
        return
    t_start = time.time()
    if args.skip_all:
        return
    if not os.path.exists('.git'):
        log.warning('Not a git repository')
        args.skip_git = True # pylint: disable=attribute-defined-outside-init
    ver = get_version()
    log.info(f'Version: {print_dict(ver)}')
    branch_name = ver.get('branch', None) if ver is not None else 'master'
    if branch_name is None or branch_name == 'unknown':
        branch_name = 'master'
    if args.version or args.skip_git:
        return
    check_ui(ver)
    check_kanvas(ver)
    commit = git('rev-parse HEAD')
    global git_commit # pylint: disable=global-statement
    git_commit = commit[:8]
    if args.quick:
        return
    try:
        import requests
    except ImportError:
        return
    commits = None
    branch_names = []
    try:
        if ver and 'url' in ver:
            url_parts = ver['url'].replace('https://github.com/', '').split('/tree/')[0]
            api_base = f'https://api.github.com/repos/{url_parts}'
        else:
            api_base = 'https://api.github.com/repos/vladmandic/sdnext'
        branches = requests.get(f'{api_base}/branches', timeout=5).json()
        if not isinstance(branches, list):
            log.error(f'Repository: branches API returned {branches!r} from {api_base}')
            return
        branch_names = [b['name'] for b in branches if 'name' in b]
        debug(f'Branch: active={branch_name} available={branch_names}')
    except Exception as e:
        log.error(f'Repository: failed to get branches: {e}')
        return
    if branch_name not in branch_names:
        log.warning(f'Repository: branch={branch_name} skipping update')
        ts('latest', t_start)
        return
    try:
        commits = requests.get(f'{api_base}/branches/{branch_name}', timeout=5).json()
        latest = commits['commit']['sha']
        if len(latest) != 40:
            log.error(f'Repository error: commit={latest} invalid')
        elif latest != commit and args.upgrade:
            global quick_allowed, restart_required # pylint: disable=global-statement
            quick_allowed = False
            log.info('Updating main repository')
            try:
                git('add .')
                git('stash')
                update('.', keep_branch=True)
                # git('git stash pop')
                ver = git('log -1 --pretty=format:"%h %ad"')
                head = git('rev-parse HEAD')
                if len(head) != 40:
                    log.error(f'Repository error: could not verify HEAD after update output="{head}"')
                elif head != commit:
                    log.info(f'Repository upgraded: {ver}')
                    log.warning('Server restart is recommended to apply changes')
                    restart_required = True
                else:
                    log.info(f'Repository unchanged: {ver}')
            except Exception:
                if not reset:
                    log.error('Repository error upgrading')
                else:
                    log.warning('Repository: retrying upgrade...')
                    git_reset()
                    check_version(reset=False)
        else:
            dt = commits["commit"]["commit"]["author"]["date"]
            commit = commits["commit"]["sha"][:8]
            log.info(f'Version: app="sd.next" latest={dt} branch={branch_name} hash={commit}')
    except Exception as e:
        log.error(f'Repository failed to check version: {e} {commits}')
    ts('latest', t_start)


def update_wiki():
    t_start = time.time()
    if args.upgrade:
        log.info('Updating Wiki')
        try:
            update(os.path.join(os.path.dirname(__file__), "wiki"))
        except Exception:
            log.error('Wiki update error')
    ts('wiki', t_start)


@lru_cache
def get_state():
    state = {
        'version': version,
        'torch': os.environ.get('TORCH_COMMAND', 'unknown'),
        'python': sys.version,
        'platform': sys.platform,
        'requirements': 'unknown',
        'installer': 'unknown',
        'extensions': {}
    }
    try:
        import hashlib
        with open('requirements.txt', 'rb') as f:
            state['requirements'] = hashlib.sha256(f.read()).hexdigest()
        with open('installer.py', 'rb') as f:
            state['installer'] = hashlib.sha256(f.read()).hexdigest()
    except Exception:
        pass
    try:
        from modules.concurrency import get_executor
        from modules.paths import extensions_builtin_dir, extensions_dir
        extension_folders = [extensions_builtin_dir] if args.safe else [extensions_builtin_dir, extensions_dir]
        ext_dirs = []
        for folder in extension_folders:
            if not os.path.isdir(folder):
                continue
            for ext in list_extensions_folder(folder, quiet=True):
                ext_dirs.append((ext, os.path.join(folder, ext)))

        def _get_commit(item):
            ext, ext_dir = item
            try:
                return ext, run('git', 'rev-parse HEAD', cwd=ext_dir)[0].stdout.strip()
            except Exception:
                return ext, ''

        with get_executor(max_workers=min(len(ext_dirs), 8), thread_name_prefix='sdnext-git') as pool:
            for ext, commit in pool.map(_get_commit, ext_dirs):
                if commit:
                    state['extensions'][ext] = commit
    except Exception:
        pass
    return state


def check_state():
    if not os.path.isfile('data/installer.json'):
        return False
    try:
        with open('data/installer.json', 'r', encoding='utf8') as f:
            saved_state = json.load(f)
        unchanged = saved_state == get_state()
        log.debug(f'State: cached={unchanged}')
        return unchanged
    except Exception:
        return False


def update_state():
    try:
        state = get_state()
        if not os.path.exists('data'):
            os.makedirs('data')
        with open('data/installer.json', 'w', encoding='utf8') as f:
            json.dump(state, f, indent=4)
        log.debug(f'State: file="{os.path.abspath("data/installer.json")}"')
    except Exception as e:
        log.error(f'State save error: {e}')


# check if we can run setup in quick mode
def check_timestamp():
    if not quick_allowed or not os.path.isfile(log_file):
        return False
    if args.quick:
        return True
    if args.skip_git:
        return True
    return check_state()


def add_args(parser):
    group_install = parser.add_argument_group('Install')
    group_install.add_argument('--quick', default=env_flag("SD_QUICK", False), action='store_true', help="Bypass version checks, default: %(default)s")
    group_install.add_argument('--reset', default=env_flag("SD_RESET", False), action='store_true', help="Reset main repository to latest version, default: %(default)s")
    group_install.add_argument('--upgrade', '--update', default=env_flag("SD_UPGRADE", False), action='store_true', help="Upgrade main repository to latest version, default: %(default)s")
    group_install.add_argument('--requirements', default=env_flag("SD_REQUIREMENTS", False), action='store_true', help="Force re-check of requirements, default: %(default)s")
    group_install.add_argument('--reinstall', default=env_flag("SD_REINSTALL", False), action='store_true', help="Force reinstallation of all requirements, default: %(default)s")
    group_install.add_argument('--uv', default=env_flag("SD_UV", False), action='store_true', help="Use uv instead of pip to install the packages")
    group_install.add_argument('--optional', default=env_flag("SD_OPTIONAL", False), action='store_true', help="Force installation of optional requirements, default: %(default)s")
    group_install.add_argument('--skip-requirements', default=env_flag("SD_SKIPREQUIREMENTS", False), action='store_true', help="Skips checking and installing requirements, default: %(default)s")
    group_install.add_argument('--skip-extensions', default=env_flag("SD_SKIPEXTENSION", False), action='store_true', help="Skips running individual extension installers, default: %(default)s")
    group_install.add_argument('--skip-git', default=env_flag("SD_SKIPGIT", False), action='store_true', help="Skips running all GIT operations, default: %(default)s")
    group_install.add_argument('--skip-torch', default=env_flag("SD_SKIPTORCH", False), action='store_true', help="Skips running Torch checks, default: %(default)s")
    group_install.add_argument('--skip-all', default=env_flag("SD_SKIPALL", False), action='store_true', help="Skips running all checks, default: %(default)s")
    group_install.add_argument('--skip-env', default=env_flag("SD_SKIPENV", False), action='store_true', help="Skips setting of env variables during startup, default: %(default)s")


def parse_args(parser):
    # command line args
    global args # pylint: disable=global-statement
    if "USED_VSCODE_COMMAND_PICKARGS" in os.environ:
        import shlex
        argv = shlex.split(" ".join(sys.argv[1:])) if "USED_VSCODE_COMMAND_PICKARGS" in os.environ else sys.argv[1:]
        log.debug('VSCode Launch')
        args = parser.parse_args(argv)
    else:
        args = parser.parse_args()
    return args


def extensions_preload(parser):
    t_start = time.time()
    pr = None
    if args.profile:
        pr = cProfile.Profile()
        pr.enable()
    if args.safe:
        log.info('Running in safe mode without user extensions')
    try:
        from modules.script_loading import preload_extensions
        from modules.paths import extensions_builtin_dir, extensions_dir
        extension_folders = [extensions_builtin_dir] if args.safe else [extensions_builtin_dir, extensions_dir]
        preload_time = {}
        for ext_dir in extension_folders:
            t0 = time.time()
            preload_extensions(ext_dir, parser)
            t1 = time.time()
            preload_time[ext_dir] = round(t1 - t0, 2)
        log.debug(f'Extension preload: {preload_time}')
    except Exception:
        log.error('Error running extension preloading')
    if args.profile and pr:
        pr.disable()
        print_profile(pr, 'Preload')
    ts('preload', t_start)


def git_reset(folder='.'):
    t_start = time.time()
    log.warning('Running GIT reset')
    global quick_allowed # pylint: disable=global-statement
    quick_allowed = False
    b = branch(folder)
    if b is None or b == '':
        b = 'master'
    git('add .')
    git('stash')
    git('merge --abort', folder=None, ignore=True)
    git('fetch --all')
    git(f'reset --hard origin/{b}')
    git(f'checkout {b}')
    git('submodule update --init --recursive')
    git('submodule sync --recursive')
    log.info('GIT reset complete')
    ts('reset', t_start)


def set_offline_mode():
    """Set Hugging Face's process-wide policy before any model libraries are imported.

    These libraries cache offline settings at import time, so changing the option
    requires a process restart. Online mode preserves user-supplied offline flags.
    """
    if opts.get('offline_mode', False):
        for key in hf_offline_environment:
            os.environ[key] = '1'
        log.info('Offline mode: Hugging Face network access disabled until restart')


def read_options():
    t_start = time.time()
    global opts # pylint: disable=global-statement
    if args.config and os.path.isfile(args.config):
        with open(args.config, encoding="utf8") as file:
            try:
                opts = json.load(file)
                if type(opts) is str:
                    opts = json.loads(opts)
            except Exception as e:
                log.error(f'Error reading options file: {file} {e}')
    if args.secrets and os.path.isfile(args.secrets):
        with open(args.secrets, encoding="utf8") as file:
            try:
                secrets = json.load(file)
                if type(secrets) is str:
                    secrets = json.loads(secrets)
                opts = opts | secrets
            except Exception as e:
                log.error(f"Error reading secrets file: {file} {e}")
    ts('options', t_start)


def ensure_base_requirements():
    t_start = time.time()
    setuptools_version = '77.0.3'
    if (args.uv or '--uv' in sys.argv) and (shutil.which('uv') is not None): # early enable uv
        args.uv = True # pylint: disable=attribute-defined-outside-init
        uv_info()

    def update_setuptools():
        local_log = logging.getLogger('sdnext.installer')
        global setuptools, distutils # pylint: disable=global-statement
        # python may ship with incompatible setuptools
        if args.uv:
            subprocess.run(f'uv pip install setuptools=={setuptools_version} wheel --python "{sys.executable}"', shell=True, check=False, env=os.environ, capture_output=True)
        else:
            subprocess.run(f'"{sys.executable}" -m pip install setuptools=={setuptools_version} wheel', shell=True, check=False, env=os.environ, capture_output=True)
        # need to delete all references to modules to be able to reload them otherwise python will use cached version
        modules = [m for m in sys.modules if m.startswith('setuptools') or m.startswith('distutils')]
        for m in modules:
            del sys.modules[m]
        try:
            setuptools = importlib.import_module('setuptools')
            sys.modules['setuptools'] = setuptools
        except ImportError as e:
            local_log.info(f'Python: version={platform.python_version()} platform={platform.system()} bin="{sys.executable}" venv="{sys.prefix}"')
            local_log.critical(f'Import: setuptools {e}')
            os._exit(1)
        try:
            distutils = importlib.import_module('distutils')
            sys.modules['distutils'] = distutils
        except ImportError as e:
            local_log.info(f'Python: version={platform.python_version()} platform={platform.system()} bin="{sys.executable}" venv="{sys.prefix}"')
            local_log.critical(f'Import: distutils {e}')
            os._exit(1)
        try:
            distutils = importlib.import_module('distutils')
            sys.modules['distutils'] = distutils
        except ImportError as e:
            local_log.info(f'Python: version={platform.python_version()} platform={platform.system()} bin="{sys.executable}" venv="{sys.prefix}"')
            local_log.critical(f'Import: distutils {e}')
            os._exit(1)

    try:
        global setuptools # pylint: disable=global-statement
        import wheel # pylint: disable=unused-import
        import setuptools # pylint: disable=redefined-outer-name
        if setuptools.__version__ != setuptools_version:
            update_setuptools()
    except ImportError:
        update_setuptools()

    # used by installer itself so must be installed before requirements
    install('rich==15.0.0', 'rich', quiet=True)
    install('psutil', 'psutil', quiet=True)
    install('requests==2.32.3', 'requests', quiet=True)
    install('Pillow==13.0.0', 'Pillow', quiet=True)
    ts('base', t_start)


# startup
ensure_base_requirements()
from modules.logger import setup_logging # must be loaded after ensure_base_requirements
from modules.logger import log as log_instance
log = log_instance
