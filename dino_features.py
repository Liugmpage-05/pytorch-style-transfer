from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from config import CACHE_DIR


class DINOFeatureExtractor(nn.Module):
    def __init__(self, device, model_name="dinov2_vits14", layers=(3, 7, 11)):
        super().__init__()
        self.device = device
        self.layers = tuple(layers)
        local_repo = CACHE_DIR / "torch" / "hub" / "facebookresearch_dinov2_main"
        if (local_repo / "hubconf.py").exists():
            self.model = torch.hub.load(
                str(local_repo),
                model_name,
                pretrained=True,
                source="local",
                trust_repo=True,
            )
        else:
            self.model = torch.hub.load(
                "facebookresearch/dinov2",
                model_name,
                pretrained=True,
                trust_repo=True,
            )
        self.model.eval()
        self.model.to(device)
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.to(device)

    def preprocess(self, image, size=448):
        image = F.interpolate(image, size=(size, size), mode="bilinear", align_corners=False)
        return (image - self.mean) / self.std

    def extract(self, image, size=448):
        x = self.preprocess(image, size=size)
        output = self.model.get_intermediate_layers(
            x,
            n=list(self.layers),
            reshape=True,
            return_class_token=True,
            norm=True,
        )
        if output and isinstance(output[0], tuple):
            patch_features = tuple(item[0] for item in output)
            class_features = tuple(item[1] for item in output)
        elif isinstance(output, tuple) and len(output) == 2:
            patch_features, class_features = output
        else:
            patch_features = output
            class_features = None
        return patch_features, class_features

    @staticmethod
    def _flatten_tokens(features):
        return features.flatten(2).transpose(1, 2)

    def structure_loss(self, content, generated, size=448):
        with torch.no_grad():
            target_patches, target_class = self.extract(content, size=size)
        predicted_patches, predicted_class = self.extract(generated, size=size)

        patch_loss = generated.new_zeros(())
        for predicted, target in zip(predicted_patches, target_patches):
            predicted_tokens = F.normalize(self._flatten_tokens(predicted), dim=-1)
            target_tokens = F.normalize(self._flatten_tokens(target), dim=-1)
            cosine = (predicted_tokens * target_tokens).sum(dim=-1)
            patch_loss = patch_loss + (1.0 - cosine).mean()

        predicted_last = F.normalize(self._flatten_tokens(predicted_patches[-1]), dim=-1)
        target_last = F.normalize(self._flatten_tokens(target_patches[-1]), dim=-1)
        predicted_relation = torch.bmm(predicted_last, predicted_last.transpose(1, 2))
        target_relation = torch.bmm(target_last, target_last.transpose(1, 2))
        relation_loss = F.mse_loss(predicted_relation, target_relation)

        class_loss = generated.new_zeros(())
        if predicted_class is not None and target_class is not None:
            predicted_class = predicted_class[-1] if isinstance(predicted_class, tuple) else predicted_class
            target_class = target_class[-1] if isinstance(target_class, tuple) else target_class
            predicted_class = F.normalize(predicted_class, dim=-1)
            target_class = F.normalize(target_class, dim=-1)
            class_loss = (1.0 - (predicted_class * target_class).sum(dim=-1)).mean()

        total = patch_loss / len(predicted_patches) + 0.25 * relation_loss + 0.05 * class_loss
        return total, {
            "dino_patch": patch_loss.detach() / len(predicted_patches),
            "dino_relation": relation_loss.detach(),
            "dino_class": class_loss.detach(),
        }

    @torch.no_grad()
    def similarity(self, content, generated, size=448):
        content_patches, content_class = self.extract(content, size=size)
        generated_patches, generated_class = self.extract(generated, size=size)

        content_tokens = F.normalize(self._flatten_tokens(content_patches[-1]), dim=-1)
        generated_tokens = F.normalize(self._flatten_tokens(generated_patches[-1]), dim=-1)
        patch_cosine = (content_tokens * generated_tokens).sum(dim=-1).mean()

        content_relation = torch.bmm(content_tokens, content_tokens.transpose(1, 2))
        generated_relation = torch.bmm(generated_tokens, generated_tokens.transpose(1, 2))
        relation = F.mse_loss(content_relation, generated_relation)

        image_cosine = generated.new_zeros(())
        if content_class is not None and generated_class is not None:
            content_class = content_class[-1] if isinstance(content_class, tuple) else content_class
            generated_class = generated_class[-1] if isinstance(generated_class, tuple) else generated_class
            image_cosine = F.cosine_similarity(content_class, generated_class, dim=-1).mean()
        return {
            "dino_image_similarity": image_cosine,
            "dino_patch_similarity": patch_cosine,
            "dino_relation_distance": relation,
        }
