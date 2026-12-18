"""Shared image file-extension definitions for SD.Next.

`IMAGE_EXTENSIONS` is the single source of truth for image file extensions
accepted by input filters, preview scans, and path validation.
Lists that combine images with other media (video/audio) or non-image files
should derive their image portion from this list instead of repeating it.
"""

IMAGE_EXTENSIONS = (
    '.jpg', '.jpeg',
    '.gif', '.agif',
    '.png', '.apng',
    '.webp',
    '.avif',
    '.heif', '.heic',
    '.tiff', '.tif',
    '.jp2',
    '.jxl',
    '.exr',
    '.bmp',
)
