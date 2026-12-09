import io
import os
import time
import re
from PIL import Image
from modules.logger import log


image_size_buckets = {
    '1K': 1024*1024,
    '2K': 2048*1024,
    '4K': 4096*1024,
}
aspect_ratios_buckets = {
    '1:1': 1/1,
    '2:3': 2/3,
    '3:2': 3/2,
    '4:3': 4/3,
    '3:4': 3/4,
    '4:5': 4/5,
    '5:4': 5/4,
    '16:9': 16/9,
    '9:16': 9/16,
    '21:9': 21/9,
    '9:21': 9/21,
}


def google_requirements():
    from installer import install # , reload
    install('google-genai==2.22.0')


def is_gemini3_plus(model_name: str) -> bool:
    m = re.search(r'gemini-(\d+)', model_name)
    return (m is not None and int(m.group(1)) >= 3) or ('nano-banana-2' in model_name) or ('nano-banana-3' in model_name)


def get_size_buckets(width: int, height: int) -> tuple[str, str]:
    aspect_ratio = width / height
    pixel_count = width * height
    closest_size = min(image_size_buckets.items(), key=lambda x: abs(x[1] - pixel_count))[0]
    closest_aspect_ratio = min(aspect_ratios_buckets.items(), key=lambda x: abs(x[1] - aspect_ratio))[0]
    return closest_size, closest_aspect_ratio


class GoogleNanoBananaPipeline():
    def __init__(self, model_name: str):
        self.skip_processing = True
        self.model = model_name
        self.max_condition_images = 14 if is_gemini3_plus(model_name) else 10 # gemini 3 mixes up to 14 reference images, older models have no documented limit
        self.condition_image_rule = {'rule': None} # sent as JPEG at the given size
        self.client = None
        self.config = None
        self.api_key = None
        google_requirements()
        log.debug(f'Load model: type=GoogleGemini model="{model_name}"')

    def txt2img(self, prompt):
        return self.client.models.generate_content(
            model=self.model,
            config=self.config,
            contents=prompt,
        )

    def img2img(self, prompt, images):
        from google import genai # pylint: disable=no-name-in-module # type: ignore
        image_bytes_list = []
        for image in images:
            image_bytes = io.BytesIO()
            image.save(image_bytes, format='JPEG')
            image_bytes_list.append(genai.types.Part.from_bytes(data=image_bytes.getvalue(), mime_type='image/jpeg'))
        return self.client.models.generate_content(
            model=self.model,
            config=self.config,
            contents=[
                *image_bytes_list,
                prompt,
            ],
        )

    def get_args(self):
        from modules.shared import opts
        # Use UI settings only - env vars are intentionally ignored
        api_key = opts.google_api_key
        project_id = opts.google_project_id
        location_id = opts.google_location_id
        use_vertexai = opts.google_use_vertexai

        has_api_key = api_key and len(api_key) > 0
        has_project = project_id and len(project_id) > 0
        has_location = location_id and len(location_id) > 0

        if has_api_key:
            self.api_key = api_key
        if use_vertexai:
            if has_api_key and (has_project or has_location):
                # Invalid: can't have both api_key AND project/location
                log.error(f'Cloud: model="{self.model}" API key and project/location are mutually exclusive')
                return None
            elif has_api_key:
                # Vertex AI Express Mode: api_key + vertexai, no project/location
                args = {'api_key': api_key, 'vertexai': True}
            elif has_project and has_location:
                # Standard Vertex AI: project/location, no api_key
                args = {'vertexai': True, 'project': project_id, 'location': location_id}
            else:
                log.error(f'Cloud: model="{self.model}" Vertex AI requires either API key (Express Mode) or project ID + location ID')
                return None
        else:
            # Gemini Developer API: api_key only
            if not has_api_key:
                log.error(f'Cloud: model="{self.model}" API key not provided')
                return None
            args = {'api_key': api_key}

        # Debug logging
        args_log = args.copy()
        if args_log.get('api_key', ''):
            args_log['api_key'] = '...' + args_log['api_key'][-4:]
        log.debug(f'Cloud: model="{self.model}" args={args_log}')
        return args

    def __call__(self, prompt: list[str], width: int, height: int, images: list[Image.Image] | None = None):
        from google import genai # pylint: disable=no-name-in-module # type: ignore
        from modules.shared import opts
        if (self.client is None) or (opts.google_api_key != self.api_key):
            args = self.get_args()
            if args is None:
                return None
            self.client = genai.Client(**args)

        image_size, aspect_ratio = get_size_buckets(width, height)
        if is_gemini3_plus(self.model):
            image_config=genai.types.ImageConfig(aspect_ratio=aspect_ratio, image_size=image_size)
        else:
            image_config=genai.types.ImageConfig(aspect_ratio=aspect_ratio)
        self.config=genai.types.GenerateContentConfig(
            response_modalities=["IMAGE"],
            image_config=image_config
        )
        log.debug(f'Cloud: model="{self.model}" prompt="{prompt}" size={image_size} ar={aspect_ratio} images={len(images) if images is not None else 0}')
        # log.debug(f'Cloud: config={self.config}')

        try:
            t0 = time.time()
            if images is not None and len(images) > 0:
                response = self.img2img(prompt, images)
            else:
                response = self.txt2img(prompt)
            t1 = time.time()
            try:
                tokens = response.usage_metadata.total_token_count
            except Exception:
                tokens = 0
            log.debug(f'Cloud: model="{self.model}" tokens={tokens} time={(t1 - t0):.2f}')
        except Exception as e:
            log.error(f'Cloud: model="{self.model}" {e}')
            return None

        image = None
        if getattr(response, 'prompt_feedback', None) is not None:
            log.error(f'Cloud: model="{self.model}" {response.prompt_feedback}')

        parts = []
        try:
            for candidate in response.candidates:
                parts.extend(candidate.content.parts)
        except Exception:
            log.error(f'Cloud: model="{self.model}" no images received')
            return None

        for part in parts:
            if part.inline_data is not None:
                image = Image.open(io.BytesIO(part.inline_data.data))
        return image


def load_nanobanana(checkpoint_info, diffusers_load_config=None): # pylint: disable=unused-argument
    from modules import sd_models
    repo_id = sd_models.path_to_repo(checkpoint_info)
    if repo_id is None or repo_id.lower() == 'none':
        log.debug(f'Load model: type=GoogleGemini model="{repo_id}"')
        return None
    pipe = GoogleNanoBananaPipeline(model_name = repo_id)
    return pipe


if __name__ == "__main__":
    import sys
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
    log.info('test')
    model = GoogleNanoBananaPipeline('gemini-3-pro-image')
    img = model(['A beautiful landscape with mountains and a river'], 1024, 1024)
    img.save('test.png')
