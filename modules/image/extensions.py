import sys


registered = False


def register_extensions():
    global registered # pylint: disable=global-statement
    if registered:
        return
    registered = True
    try:
        from installer import install
    except Exception:
        pass
    try:
        install('pillow-heif==1.9.0', quiet=True)
    except Exception:
        pass
    try:
        import pillow_heif
        pillow_heif.register_heif_opener()
    except Exception:
        pass
    try:
        if int(sys.version_info.minor) >= 15:
            pass # avif-plugin fails to build, but basic support is merged into pil
        else:
            install('pillow-avif-plugin==1.6.0', quiet=True)
    except Exception:
        pass
    try:
        import pillow_avif # pylint: disable=unused-import
    except Exception:
        pass
    try:
        if int(sys.version_info.minor) >= 15:
            install('maturin==1.16.0', ignore=True, quiet=True)
            install('puccinialin==0.1.14', ignore=True, quiet=True)
            install('pillow-jxl-plugin==1.3.8', quiet=True, uv=False, no_build_isolation=True)
        else:
            install('pillow-jxl-plugin==1.3.8', quiet=True)
    except Exception:
        pass
    try:
        import pillow_jxl # pylint: disable=unused-import
    except Exception:
        pass
    try:
        if int(sys.version_info.minor) >= 13:
            install('scikit-build-core==1.1.2', ignore=True, quiet=True)
            install('OpenEXR==3.3.5', 'OpenEXR', quiet=False, fallback=False, uv=False)
        else:
            install('OpenEXR==3.3.5', 'OpenEXR', quiet=False, fallback=False)
        from modules.image.exr import register_openexr
        register_openexr()
    except Exception:
        pass


if not registered:
    register_extensions()
