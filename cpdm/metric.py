"""CPDM Metric (CM) implementation matching Eqs. (1)-(6) of the paper.

Returned CM scores are fractions in [0, 1] (multiply by 100 for percentages).
"""
import hashlib
from pathlib import Path

import torch
from torch.nn import functional as F

WEIGHTS = (0.5, 0.1, 60000.0, 40.0)
BOUNDS = (1.0, 50.0)
CLIP_SHA256 = "b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836"


def semantic_loss(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Eq. (2): squared Euclidean distance between L2-normalized CLIP embeddings."""
    if x.shape != y.shape or x.ndim != 2:
        raise ValueError("Expected aligned 2D embedding batches")
    if (x.norm(dim=1) == 0).any() or (y.norm(dim=1) == 0).any():
        raise ValueError("CLIP embeddings must be nonzero")
    return (F.normalize(x, dim=1) - F.normalize(y, dim=1)).square().sum(dim=1)


def gram(features: torch.Tensor) -> torch.Tensor:
    """Eq. (3): volume-normalized Gram matrix, F F^T / (C * H * W)."""
    _, c, h, w = features.shape
    f = features.flatten(2)
    return torch.bmm(f, f.transpose(1, 2)) / (c * h * w)


def layer_loss(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Eq. (4): squared Frobenius distance between layer-wise Gram matrices."""
    if x.shape != y.shape:
        raise ValueError("Mismatched feature shapes")
    return (gram(x) - gram(y)).square().sum(dim=(1, 2))


def style_loss(losses: torch.Tensor, weights=WEIGHTS) -> torch.Tensor:
    """Eq. (5): weighted sum across the four InceptionV3 feature stages."""
    if losses.ndim != 2 or losses.shape[1] != len(weights):
        raise ValueError("Expected one column per InceptionV3 feature stage")
    return (losses * losses.new_tensor(weights)).sum(dim=1)


def similarity(semantic: torch.Tensor, style: torch.Tensor, bounds=BOUNDS) -> torch.Tensor:
    """Eq. (6): clipped multiplicative coupling mapped to [0, 1]."""
    if semantic.shape != style.shape:
        raise ValueError("Refuse to broadcast unrelated pairs")
    a, b = bounds
    product = semantic * style
    if not torch.isfinite(product).all() or (semantic < 0).any() or (style < 0).any():
        raise ValueError("Nonfinite or negative discrepancy")
    return 1.0 - ((product.clamp(a, b) - a) / (b - a)).square()


def clip_preprocess():
    from torchvision import transforms as T

    return T.Compose(
        [
            T.Resize(224, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize(
                (0.48145466, 0.4578275, 0.40821073),
                (0.26862954, 0.26130258, 0.27577711),
            ),
        ]
    )


def inception_preprocess(image):
    from torchvision.transforms.functional import to_tensor

    x = to_tensor(image)
    return F.interpolate(
        (x - x.mean())[None], size=(299, 299), mode="bilinear", align_corners=False
    )[0]


def inception_model():
    from pytorch_fid.inception import InceptionV3

    return InceptionV3(
        [0, 1, 2, 3], resize_input=False, normalize_input=True, requires_grad=False
    ).eval()


class ClipVision:
    """Image-only forward pass for official OpenAI CLIP ViT-L/14 (224px)."""

    def __init__(self, archive, device="cpu"):
        with Path(archive).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != CLIP_SHA256:
                raise ValueError("Incorrect CLIP archive SHA-256")
        model = torch.jit.load(str(archive), map_location="cpu")
        self.params = {
            k[7:]: v.to(device=device, dtype=torch.float32)
            for k, v in model.state_dict().items()
            if k.startswith("visual.")
        }
        if self.params["positional_embedding"].shape != (257, 1024):
            raise ValueError("Expected ViT-L/14 with 224px input")

    @torch.inference_mode()
    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        w = self.params

        def ln(x, k):
            return F.layer_norm(x, (1024,), w[k + ".weight"], w[k + ".bias"])

        def linear(x, k):
            return F.linear(x, w[k + ".weight"], w[k + ".bias"])

        x = F.conv2d(images, w["conv1.weight"], stride=14).flatten(2).transpose(1, 2)
        x = torch.cat((w["class_embedding"].expand(len(x), 1, -1), x), 1)
        x = ln(x + w["positional_embedding"], "ln_pre")
        for i in range(24):
            p = f"transformer.resblocks.{i}."
            z = F.linear(
                ln(x, p + "ln_1"),
                w[p + "attn.in_proj_weight"],
                w[p + "attn.in_proj_bias"],
            )
            q, k, v = z.view(len(x), 257, 3, 16, 64).permute(2, 0, 3, 1, 4).unbind(0)
            attn = F.scaled_dot_product_attention(q, k, v)
            x = x + linear(attn.transpose(1, 2).reshape_as(x), p + "attn.out_proj")
            z = linear(ln(x, p + "ln_2"), p + "mlp.c_fc")
            x = x + linear(z * torch.sigmoid(1.702 * z), p + "mlp.c_proj")
        return ln(x[:, 0, :], "ln_post") @ w["proj"]
