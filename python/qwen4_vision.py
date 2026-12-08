"""Load the checkpoint's Qwen4 vision backbone and build multimodal prompts."""
from contextlib import ExitStack
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO

import torch
from transformers import Qwen4MoeConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeModel, Qwen4MoeVisionModel, Qwen4MoeVisionRotaryEmbedding,
)

from qwen4_static import deterministic_prefill_mode


@dataclass
class VisionPrompt:
    ids: list[int]
    pixels: torch.Tensor
    grids: torch.Tensor
    positions: torch.Tensor
    delta: int
    identity: tuple[bytes, ...]


class VisionEncoder:
    # Reuse the upstream positional algorithm without constructing a second text model.
    get_vision_position_ids = Qwen4MoeModel.get_vision_position_ids
    get_rope_index = Qwen4MoeModel.get_rope_index

    def __init__(self, engine, *, dtype=torch.bfloat16):
        try:
            from PIL import Image
            from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil
        except ImportError as error:
            raise ValueError("image input requires Pillow in the KiloArc Python environment") from error
        self.image = Image
        self.engine, self.dtype = engine, dtype
        self.config = Qwen4MoeConfig.from_pretrained(engine.source.root, local_files_only=True)
        if self.config.vision_config is None:
            raise ValueError("the checkpoint has no vision backbone")
        self.processor = Qwen2VLImageProcessorPil.from_pretrained(engine.source.root, local_files_only=True)
        self.model = None

    def prompt(self, messages, inputs, **chat):
        try:
            with ExitStack() as stack:
                images = [stack.enter_context(self.image.open(BytesIO(data))).convert("RGB") for data in inputs]
        except (OSError, ValueError, self.image.DecompressionBombError) as error:
            raise ValueError("cannot read the supplied image") from error
        encoded = self.processor(images=images, return_tensors="pt")
        grids = encoded["image_grid_thw"]
        markers = self.engine.chat(messages, **chat)
        image_id = self.config.image_token_id
        if markers.count(image_id) != len(inputs):
            raise ValueError("image placeholders and image inputs do not match")
        merge = self.config.vision_config.spatial_merge_size
        counts = iter((grids.prod(dim=-1)//merge**2).tolist())
        ids = []
        for token in markers:
            if token == image_id:
                ids.extend([token]*next(counts))
            else:
                ids.append(token)
        tensor = torch.tensor([ids], dtype=torch.long)
        positions, offset = self.get_rope_index(tensor, (tensor==image_id).int(), image_grid_thw=grids)
        return VisionPrompt(ids, encoded["pixel_values"], grids, positions, int(offset),
                            tuple(sha256(data).digest() for data in inputs))

    def load(self):
        device = self.engine.device
        cfg = self.config.vision_config
        cfg._attn_implementation = "eager"
        with torch.device("meta"):
            vision = Qwen4MoeVisionModel(cfg)
        source = self.engine.source
        prefix = "model.visual."
        state = {name.removeprefix(prefix): source.tensor(name).to(device, dtype=self.dtype)
                 for name in source.index if name.startswith(prefix)}
        if not state:
            raise ValueError("the checkpoint does not contain vision weights")
        vision.load_state_dict(state, assign=True)
        vision.rotary_emb = Qwen4MoeVisionRotaryEmbedding(cfg).to(device)
        self.model = vision.eval()

    def embed(self, prompt):
        if self.model is None:
            self.load()
        device = self.engine.device
        ids = torch.tensor([prompt.ids], device=device)
        base = self.engine.model.embed_tokens(ids)
        pixels = prompt.pixels.to(device, dtype=base.dtype)
        # Without deterministic oneDNN kernels the same image can embed differently.
        with deterministic_prefill_mode(self.engine.deterministic):
            features = self.model(pixels, grid_thw=prompt.grids.to(device)).pooler_output
        mask = ids == self.config.image_token_id
        if features.shape != (prompt.ids.count(self.config.image_token_id), base.size(-1)):
            raise ValueError("vision embeddings do not match the image placeholder span")
        return base.masked_scatter(mask.unsqueeze(-1), features.to(base.dtype))
