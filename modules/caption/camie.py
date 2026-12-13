import json
from PIL import Image
import torch
import torch.nn as nn
import timm
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from modules import shared, devices, sd_models
from modules.image import convert
from modules.sd_offload_aux import register_aux, deregister_aux, move_aux_to_gpu, offload_aux
from modules.logger import log


MODEL_REPO = 'Camais03/camie-tagger-v2'
MODEL_FILE = 'camie-tagger-v2.safetensors'
METADATA_FILE = 'camie-tagger-v2-metadata.json'
THRESHOLD = 0.49183673469387756
IMAGE_MEAN = [0.485, 0.456, 0.406]
IMAGE_STD = [0.229, 0.224, 0.225]

model: nn.Module | None = None
tags: list[str] | None = None


class _VisionBackbone(nn.Module):
    def __init__(self, model_name: str, image_size: int):
        super().__init__()
        self.vit = timm.create_model(model_name, pretrained=False, img_size=image_size, num_classes=0)

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        vit = self.vit
        batch_size = image.shape[0]
        tokens = vit.patch_embed(image)
        cls_token = vit.cls_token.expand(batch_size, -1, -1)
        tokens = torch.cat((cls_token, tokens), dim=1)
        if vit.pos_embed is not None:
            tokens = tokens + vit.pos_embed[:, :tokens.shape[1]]
        tokens = vit.pos_drop(tokens)
        blocks = vit.blocks
        if not isinstance(blocks, (nn.Sequential, nn.ModuleList)):
            raise TypeError(f'Unsupported ViT block container: {type(blocks).__name__}')
        for block in blocks:
            tokens = block(tokens)
        tokens = vit.norm(tokens)
        cls_token = tokens[:, 0]
        patch_tokens = tokens[:, 1:]
        grid_size = int(patch_tokens.shape[1] ** 0.5)
        patch_map = patch_tokens.transpose(1, 2).reshape(batch_size, -1, grid_size, grid_size)
        return patch_map, cls_token


class CamieTagger(nn.Module):
    def __init__(self, total_tags: int, model_name: str, image_size: int, num_heads: int, tag_context_size: int):
        super().__init__()
        self.backbone = _VisionBackbone(model_name, image_size)
        embedding_dim = self.backbone.vit.embed_dim
        self.total_tags = total_tags
        self.tag_context_size = tag_context_size
        self.tag_embedding = nn.Embedding(total_tags, embedding_dim)
        self.tag_bias = nn.Parameter(torch.zeros(total_tags))
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=embedding_dim,
            num_heads=num_heads,
            dropout=0.0,
            batch_first=True,
        )
        self.cross_norm = nn.LayerNorm(embedding_dim)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        patch_map, cls_token = self.backbone(image)
        image_tokens = patch_map.flatten(2).transpose(1, 2)
        global_features = 0.5 * (image_tokens.mean(dim=1) + cls_token)
        tag_weights = self.tag_embedding.weight.to(global_features.dtype)
        tag_bias = self.tag_bias.to(global_features.dtype)
        initial_logits = global_features @ tag_weights.t() + tag_bias

        candidate_indices = torch.topk(
            initial_logits.sigmoid(),
            k=min(self.tag_context_size, self.total_tags),
            dim=1,
            largest=True,
            sorted=True,
        ).indices
        candidate_embeddings = self.tag_embedding(candidate_indices).to(global_features.dtype)
        attended_features, _ = self.cross_attention(candidate_embeddings, image_tokens, image_tokens)
        attended_features = self.cross_norm(attended_features)
        candidate_logits = (attended_features * candidate_embeddings).sum(dim=-1)

        refined_logits = initial_logits.clone()
        refined_logits.scatter_(1, candidate_indices, candidate_logits)
        return refined_logits


def prepare_image(image: Image.Image, target_size: int = 512) -> torch.Tensor:
    image = image.convert('RGB')
    width, height = image.size
    scale = min(target_size / width, target_size / height)
    resized = image.resize(
        (int(width * scale), int(height * scale)),
        Image.Resampling.LANCZOS,
    )
    padded = Image.new('RGB', (target_size, target_size), (0, 0, 0))
    padded.paste(resized, ((target_size - resized.width) // 2, (target_size - resized.height) // 2))
    return convert.normalize(convert.to_tensor(padded), mean=IMAGE_MEAN, std=IMAGE_STD)


def load():
    global model, tags  # pylint: disable=global-statement
    if model is None:
        model_path = hf_hub_download(
            repo_id=MODEL_REPO,
            filename=MODEL_FILE,
            cache_dir=shared.opts.hfcache_dir,
            local_files_only=shared.opts.offline_mode,
        )
        metadata_path = hf_hub_download(
            repo_id=MODEL_REPO,
            filename=METADATA_FILE,
            cache_dir=shared.opts.hfcache_dir,
            local_files_only=shared.opts.offline_mode,
        )
        with open(metadata_path, encoding='utf8') as file:
            metadata = json.load(file)

        model_info = metadata['model_info']
        dataset_info = metadata['dataset_info']
        total_tags = dataset_info['total_tags']
        index_to_tag = dataset_info['tag_mapping']['idx_to_tag']
        loaded_tags = [index_to_tag[str(index)] for index in range(total_tags)]
        if model_info['img_size'] != 512 or len(loaded_tags) != total_tags:
            raise ValueError(f'Camie metadata is incompatible with {MODEL_REPO}')

        loaded_model = CamieTagger(
            total_tags=total_tags,
            model_name=model_info['backbone'],
            image_size=model_info['img_size'],
            num_heads=model_info['num_attention_heads'],
            tag_context_size=model_info['tag_context_size'],
        )
        loaded_model.load_state_dict(load_file(model_path, device='cpu'), strict=True)
        loaded_model.to(dtype=devices.dtype)
        loaded_model.eval()
        model = loaded_model
        tags = loaded_tags
        register_aux('camie', model, unload_callback=unload)
        log.info(f'LLM: type=vlm model="Camie Tagger v2" repo="{MODEL_REPO}" tags={len(tags)}')
    move_aux_to_gpu('camie')


def unload():
    global model, tags  # pylint: disable=global-statement
    if model is not None:
        log.debug('Camie unload')
        deregister_aux('camie')
        sd_models.move_model(model, devices.cpu, force=True)
        model = None
        tags = None
        devices.torch_gc(force=True)


def predict(image: Image.Image) -> str:
    load()
    try:
        image_tensor = prepare_image(image).unsqueeze(0).to(device=devices.device, dtype=devices.dtype)
        with devices.llm_context():
            probabilities = model(image_tensor).sigmoid()[0].float().cpu()
    finally:
        offload_aux('camie')

    selected = torch.nonzero(probabilities >= THRESHOLD).flatten()
    selected = selected[torch.argsort(probabilities[selected], descending=True)]
    if shared.opts.tagger_show_scores:
        predicted_tags = [f'{tags[index]}:{probabilities[index]:.2f}' for index in selected]
    else:
        predicted_tags = [tags[index] for index in selected]
    return ', '.join(predicted_tags)
