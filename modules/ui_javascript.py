import os

import gradio.routes

from modules import extensions, scripts_manager, shared, theme
from modules.logger import log
from modules.paths import data_path, script_path


def webpath(fn):
    if fn.startswith(script_path):
        uri = os.path.relpath(fn, script_path)
    else:
        uri = fn
    uri = uri.replace('\\', '/')
    uri = f'file={uri}?{int(os.path.getmtime(fn))}'
    return uri


def html_head():
    head = ''
    main = ['sdnext.mjs']
    skip = ['login.js']
    for js in main:
        # script_js = os.path.join(script_path, 'javascript', js)
        script_js = os.path.join(script_path, "ui", "dist", js)
        if '.esm' in js or '.mjs' in js:
            head += f'<script type="module" src="{webpath(script_js)}"></script>\n'
        else:
            head += f'<script type="text/javascript" src="{webpath(script_js)}"></script>\n'
    added = []
    scripts = []
    scripts += scripts_manager.list_scripts('javascript', ".js")
    scripts += scripts_manager.list_scripts('javascript', ".mjs")
    scripts += scripts_manager.list_scripts('dist', ".mjs")
    for script in scripts:
        if script.filename in main or script.filename in skip:
            continue
        if ('.esm' in script.filename) or ('.mjs' in script.filename):
            head += f'<script type="module" src="{webpath(script.path)}"></script>\n'
        else:
            head += f'<script type="text/javascript" defer src="{webpath(script.path)}"></script>\n'
        added.append(script.path)
    added = [a.replace(script_path, '').replace('\\', '/') for a in added]
    added = [a.replace('extensions-builtin/', '') for a in added]
    log.debug(f'UI scripts: {added}')
    return head


def html_body():
    body = ''
    inline = ''
    if shared.opts.theme_style != 'Auto':
        # set_theme is defined by the deferred ui/dist/sdnext.mjs module which runs after document parsing,
        # so defer the call to DOMContentLoaded to avoid a ReferenceError on first page load
        style = shared.opts.theme_style.lower()
        inline += (
            f"function apply_theme_style() {{ window.set_theme?.('{style}'); }}\n"
            "if (typeof window.set_theme === 'function') { apply_theme_style(); }\n"
            "else { document.addEventListener('DOMContentLoaded', apply_theme_style, { once: true }); }\n"
        )
    body += f'<script type="text/javascript">{inline}</script>\n'
    return body


def html_login():
    # fn = os.path.join(script_path, 'javascript', 'login.js')
    fn = os.path.join(script_path, "ui", "js", "login.js")
    with open(fn, encoding='utf8') as f:
        inline = f.read()
    js = f'<script type="text/javascript">{inline}</script>\n'
    return js


def html_css(css: list[str]):
    def stylesheet(fn):
        return f'<link rel="stylesheet" property="stylesheet" href="{webpath(fn)}">\n'

    head = ''
    for cssfile in css:
        # f = os.path.join(script_path, 'javascript', cssfile)
        f = os.path.join(script_path, 'ui', 'css', cssfile)
        if os.path.isfile(f):
            head += stylesheet(f)
    for cssfile in scripts_manager.list_files_with_name("style.css"):
        if not os.path.isfile(cssfile):
            continue
        head += stylesheet(cssfile)
    for cssfile in scripts_manager.list_files_with_name("dist/style.css"):
        if not os.path.isfile(cssfile):
            continue
        head += stylesheet(cssfile)

    usercss = os.path.join(data_path, "user.css") if os.path.exists(os.path.join(data_path, "user.css")) else None

    if shared.cmd_opts.theme is not None:
        # resolve theme type from cmd option; assume ModernUI if type is not specified
        cmd_theme = shared.cmd_opts.theme.strip()
        if '/' in cmd_theme:
            cmd_theme = cmd_theme.split('/', 1)[0]
        if cmd_theme.lower() == 'standard':
            shared.opts.theme_type = 'Standard'
        elif cmd_theme.lower() in ('none', 'gradio', 'huggingface'):
            shared.opts.theme_type = 'None'
        else:
            shared.opts.theme_type = 'Modern'

    if shared.opts.theme_type == 'Standard':
        if shared.opts.gradio_theme == 'Default':
            shared.opts.gradio_theme = 'black-teal'
        themecss = os.path.join(script_path, 'ui', 'css', f"{shared.opts.gradio_theme}.css")
        if not os.path.exists(themecss):
            log.error(f'UI theme: type={shared.opts.theme_type} css="{themecss}" path="{os.getcwd()}" not found')
            shared.opts.gradio_theme = 'black-teal'
        themecss = os.path.join(script_path, 'ui', 'css', f"{shared.opts.gradio_theme}.css")
        head += stylesheet(themecss)
        log.info(f'UI theme: type={shared.opts.theme_type} css="{themecss}" base="{css}" user="{usercss}"')

    elif shared.opts.theme_type == 'Modern':
        if shared.opts.gradio_theme == 'black-teal':
            shared.opts.gradio_theme = 'Default'
        theme_folder = next((e.path for e in extensions.extensions if e.name == 'sdnext-modernui'), None)
        themecss = os.path.join(theme_folder or '', 'themes', f'{shared.opts.gradio_theme}.css')
        if not os.path.exists(themecss):
            log.error(f'UI theme: type={shared.opts.theme_type} css="{themecss}" not found')
            shared.opts.gradio_theme = 'Default'
        themecss = os.path.join(theme_folder or '', 'themes', f'{shared.opts.gradio_theme}.css')
        head += stylesheet(themecss)
        log.info(f'UI theme: type={shared.opts.theme_type} css="{themecss}" base="{css}" user="{usercss}"')

    if usercss is not None:
        head += stylesheet(usercss)

    return head


def reload_javascript():
    title = '<title>SD.Next</title>'
    # manifest = f'<link rel="manifest" href="{webpath(os.path.join(script_path, "ui", "manifest", "manifest.json"))}">'
    manifest = '<link rel="manifest" href="manifest">'
    login = html_login()
    js = html_head()

    css_files: list[str] = []
    if (css_base := theme.reload_gradio_theme(shared.opts, shared.cmd_opts)) is not None:
        css_files.append(css_base)
    css_files.append("timesheet.css")

    css = html_css(css_files)
    body = html_body()

    def template_response(*args, **kwargs):
        res = shared.GradioTemplateResponseOriginal(*args, **kwargs)
        res.body = res.body.replace(b'<head>', f'<head>{title}'.encode())
        res.body = res.body.replace(b'</head>', f'{manifest}</head>'.encode())
        res.body = res.body.replace(b'</head>', f'{login}</head>'.encode())
        res.body = res.body.replace(b'</head>', f'{js}</head>'.encode())
        res.body = res.body.replace(b'</body>', f'{css}{body}</body>'.encode())
        lines = res.body.decode("utf8").split('\n')
        for line in lines:
            if 'meta name="twitter:' in line:
                res.body = res.body.replace(line.encode("utf8"), b'')
            if 'iframeResizer.contentWindow' in line:
                res.body = res.body.replace(line.encode("utf8"), b'src="file=ui/js/iframeResizer.js"')
        res.init_headers()
        return res

    gradio.routes.templates.TemplateResponse = template_response


if not hasattr(shared, 'GradioTemplateResponseOriginal'):
    shared.GradioTemplateResponseOriginal = gradio.routes.templates.TemplateResponse
