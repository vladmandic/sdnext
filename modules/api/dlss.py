import os
from uuid import uuid4
from fastapi.exceptions import HTTPException
from pydantic import BaseModel, Field
from modules import progress
from modules.api import helpers
from modules.logger import log
from modules.scripts_postprocessing import PostprocessedImage


class ReqDLSS(BaseModel):
    """Run DLSS operations directly on an image or a server-local video file with all options exposed.

    Field names and defaults mirror the UI controls so script parameters such as
    nvidia_dlss:dlss_enabled map one-to-one onto this request."""
    image: str = Field(default="", title="Image", description="Base64 encoded input image (PNG/JPEG). Required unless 'video' is set.")
    video: str | None = Field(default=None, title="Video", description="Server-local path to an input video file. Required unless 'image' is set.")

    # operations and advanced
    dlss_enabled: list[str] | str = Field(default=[], title="Operations", description='DLSS operations to run, each one of "NeuralRender", "SuperRes", "FrameGen". A comma-separated string is also accepted.')
    dlss_graph: bool = Field(default=False, title="CUDA graph", description="Use CUDA graphs for the DLSS pipelines.")
    dlss_chunk: int = Field(default=131072, ge=0, le=262144, title="Chunk size", description="Transformer chunk size in tokens passed to the DLSS pipelines.")
    dlss_full: bool = Field(default=False, title="Full precision", description="Run the pipelines in float32 instead of float16.")

    # NeuralRender
    nr_profile: str = Field(default="Standard", title="NR profile", description="NeuralRender profile.")
    nr_motion: str = Field(default="Medium", title="NR motion vector", description='NeuralRender motion vector mode: "Fast", "Medium", "Quality" or "Zero".')
    nr_scale: float = Field(default=1.0, ge=0.1, le=4.0, title="NR scale", description="NeuralRender scaling factor applied before reconstruction.")
    nr_intensity: float = Field(default=1.0, ge=0.0, le=2.0, title="NR intensity", description="NeuralRender reconstruction intensity.")
    nr_detail: float = Field(default=1.0, ge=0.0, le=2.0, title="NR detail", description="NeuralRender detail strength.")
    nr_colour: float = Field(default=1.0, ge=0.0, le=2.0, title="NR colour", description="NeuralRender colour strength.")
    nr_blend: float = Field(default=0.73974, ge=0.0, le=1.0, title="NR blend", description="NeuralRender blend scale against the input frame.")
    nr_radius: float = Field(default=4.0, ge=1.0, le=16.0, title="NR radius", description="NeuralRender detail radius in pixels.")
    nr_threshold: float = Field(default=0.3, ge=0.0, le=1.0, title="NR scene threshold", description="NeuralRender scene-cut detection threshold.")
    nr_normalized: float = Field(default=0.0, ge=0.0, le=1.0, title="NR normalized style", description="NeuralRender normalized style amount.")
    nr_local_tone: float = Field(default=1.0, ge=0.0, le=2.0, title="NR local tone", description="NeuralRender local tone strength.")
    nr_local_structure: float = Field(default=1.0, ge=0.0, le=2.0, title="NR local structure", description="NeuralRender local structure strength.")
    nr_skin_structure: float = Field(default=0.0, ge=0.0, le=2.0, title="NR skin structure", description="NeuralRender skin structure strength.")
    nr_mask_structure: float = Field(default=0.0, ge=0.0, le=2.0, title="NR mask structure", description="NeuralRender mask structure strength.")

    # SuperRes
    ss_profile: str = Field(default="Ultra", title="SS profile", description="SuperRes profile.")
    ss_scale: float = Field(default=2.0, ge=1.0, le=4.0, title="SS scale", description="SuperRes upscale factor.")
    ss_detail: float = Field(default=1.0, ge=0.0, le=2.0, title="SS detail strength", description="SuperRes detail strength.")
    ss_colour: float = Field(default=1.0, ge=0.0, le=2.0, title="SS colour strength", description="SuperRes colour strength.")
    ss_radius: float = Field(default=4.0, ge=1.0, le=16.0, title="SS detail radius", description="SuperRes detail radius in pixels.")
    ss_threshold: float = Field(default=0.4, ge=0.0, le=1.0, title="SS scene threshold", description="SuperRes scene-cut detection threshold.")

    # FrameGen
    fg_profile: str = Field(default="None", title="FG profile", description="FrameGen profile.")
    fg_mode: str = Field(default="fps", title="FG mode", description='FrameGen mode: "fps" multiplies the output frame rate, "slowmo" keeps it.')
    fg_factor: int = Field(default=2, ge=2, le=4, title="FG factor", description="FrameGen frame interpolation factor.")
    fg_threshold: float = Field(default=0.4, ge=0.0, le=1.0, title="FG scene threshold", description="FrameGen scene-cut detection threshold.")

    # video encoding
    mp4_codec: str | None = Field(default=None, title="Video codec", description="Output video codec for video processing; unset uses the codec defaults for the video type.")
    mp4_ext: str | None = Field(default=None, title="Video format", description="Output video container extension; unset uses the codec default.")
    mp4_pix: str | None = Field(default=None, title="Pixel format", description="Output pixel format; unset uses the codec default.")
    mp4_opt: str | None = Field(default=None, title="FFmpeg options", description="Output FFmpeg options; unset uses the codec defaults.")


class ResDLSS(BaseModel):
    """DLSS output: base64 image for image input, or the saved video path for video input."""
    image: str = Field(default="", title="Image", description="Processed output image as base64; empty when a video file was processed.")
    video: str = Field(default="", title="Video", description="Server-local path of the processed output video; empty for image input.")
    info: dict = Field(default={}, title="Info", description="Processing info from the DLSS run.")


class APIDLSS:
    """Direct /sdapi/v1/dlss interface over the DLSS pipelines without a base generation pass."""
    def __init__(self, queue_lock):
        self.queue_lock = queue_lock

    def get_dlss_info(self):
        """Return every DLSS option: operations, dynamic profiles and choices, plus the request schema with defaults and ranges."""
        from modules.dlss import NR_PROFILES, VSR_PROFILES, FG_PROFILES # pylint: disable=import-outside-toplevel
        return {
            'operations': ['NeuralRender', 'SuperRes', 'FrameGen'],
            'neuralrender': {'profiles': list(NR_PROFILES), 'motion': ['Fast', 'Medium', 'Quality', 'Zero']},
            'superres': {'profiles': list(VSR_PROFILES)},
            'framegen': {'profiles': list(FG_PROFILES), 'modes': ['fps', 'slowmo'], 'factor': [2, 3, 4]},
            'request': ReqDLSS.model_json_schema(),
        }

    def post_dlss(self, req: ReqDLSS):
        """Run the selected DLSS operations directly on an image or a server-local video file.

        Image input returns the processed image; video input writes an output file and returns its path."""
        from scripts.dlss.dlss_run import dlss_run # pylint: disable=import-outside-toplevel
        operations = req.dlss_enabled
        if isinstance(operations, str):
            operations = [op.strip() for op in operations.split(',')]
        recognized = set()
        for op in operations: # match dlss_run's order for overlapping names
            name = op.lower()
            if 'neural' in name or name == 'n':
                recognized.add('NeuralRender')
            elif 'frame' in name or name in ('fg', 'f'):
                recognized.add('FrameGen')
            elif 'super' in name or 'vsr' in name or name == 's':
                recognized.add('SuperRes')
        if not recognized:
            raise HTTPException(status_code=422, detail="dlss_enabled must list at least one operation: NeuralRender, SuperRes, FrameGen")
        image = helpers.decode_base64_to_image(req.image) if req.image else None
        if image is None and not req.video:
            raise HTTPException(status_code=422, detail="image or video is required")
        if req.video and not os.path.isfile(req.video):
            raise HTTPException(status_code=422, detail=f'video file not found: {req.video}')
        if image is not None and recognized == {'FrameGen'}:
            raise HTTPException(status_code=422, detail="FrameGen alone requires a video with at least two frames. Omit the image.")
        pp = PostprocessedImage(image=image, video=req.video, save_output=False)
        kwargs = req.model_dump(exclude={'image', 'video'})
        with self.queue_lock: # serialize with generations so the DLSS pipelines do not compete for gpu/VRAM mid-sampling
            from modules import call_queue # pylint: disable=import-outside-toplevel
            result = call_queue.run_on_gpu_thread(
                progress.run_tracked_task,
                f'task(api-dlss-{uuid4().hex})',
                'DLSS',
                dlss_run, None, pp, **kwargs,
            )
        if result is None:
            raise HTTPException(status_code=500, detail="DLSS returned no output; check enabled operations and installed DLSS models")
        if result.image is None and result.video is None:
            log.error(f'API: DLSS empty result: {req.dlss_enabled}')
            raise HTTPException(status_code=500, detail="DLSS returned no output")
        return ResDLSS(
            image=helpers.encode_pil_to_base64(result.image) if result.image is not None else '',
            video=result.video if result.video is not None else '',
            info=pp.info or {},
        )


def register_api(api):
    instance = APIDLSS(api.queue_lock)
    api.add_api_route("/sdapi/v1/dlss", instance.get_dlss_info, methods=["GET"], response_model=dict, tags=["Processing"])
    api.add_api_route("/sdapi/v1/dlss", instance.post_dlss, methods=["POST"], response_model=ResDLSS, tags=["Processing"])
