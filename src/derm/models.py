"""
EfficientNet-B0 fine-tuning for HAM10000.

Why EfficientNet-B0 (not B3, not ViT)
-------------------------------------
- ~5M params, fits a Colab T4 with batch size 64
- Pretrained ImageNet weights generalize well to medical photography
- Faster training cycles → more iteration in 4 weeks
- Bigger backbones improve accuracy by 1-2 points but quadruple training time
  and consume the entire Colab session for one experiment

Why we keep the dropout
-----------------------
EfficientNet-B0 has dropout=0.2 in its classifier head by default. We KEEP this
during inference for our MC Dropout uncertainty quantification (week 2 work).
This is intentional design, not a bug.
"""

from __future__ import annotations

from typing import Iterator

import torch
import torch.nn as nn
from torch import Tensor


def build_model(num_classes: int = 7, pretrained: bool = True) -> nn.Module:
    """Build EfficientNet-B0 with a fresh classifier head.

    Returns a model that:
    - Has ImageNet-pretrained features (when ``pretrained=True``)
    - Has a fresh classifier with the right number of classes
    - Keeps the default dropout=0.2 in the classifier (used for MC Dropout)
    """
    from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

    weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = efficientnet_b0(weights=weights)

    # Replace the classifier. The default head is:
    #   Sequential(Dropout(p=0.2), Linear(1280, 1000))
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.2, inplace=True),
        nn.Linear(in_features, num_classes),
    )
    return model


def freeze_backbone(model: nn.Module) -> None:
    """Freeze all parameters except the classifier head.

    Useful for the first few epochs ("warmup"): train just the new head on top
    of frozen features, then unfreeze and fine-tune the whole thing. Reduces
    catastrophic forgetting when the dataset is small.
    """
    for name, param in model.named_parameters():
        param.requires_grad = name.startswith("classifier.")


def unfreeze_all(model: nn.Module) -> None:
    """Unfreeze every parameter for full fine-tuning."""
    for param in model.parameters():
        param.requires_grad = True


def trainable_params(model: nn.Module) -> Iterator[nn.Parameter]:
    """Yield only the params with requires_grad=True (for the optimizer)."""
    return (p for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# MC Dropout inference (used in week 2, scaffolded here so the model module
# is feature-complete from day 1)
# ---------------------------------------------------------------------------

def enable_mc_dropout(model: nn.Module) -> None:
    """Set the model to eval() but force dropout layers to stay active.

    This gives us stochastic forward passes for uncertainty quantification.
    Standard ``model.eval()`` disables dropout; this re-enables only dropout
    while keeping batch-norm in eval mode.
    """
    model.eval()
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.train()


@torch.no_grad()
def mc_dropout_predict(
    model: nn.Module,
    inputs: Tensor,
    *,
    n_samples: int = 30,
) -> tuple[Tensor, Tensor]:
    """Run multiple stochastic forward passes and return mean + std of softmax.

    Returns:
        mean_probs: (B, num_classes) — average softmax across samples
        std_probs: (B, num_classes) — std of softmax across samples (uncertainty)
    """
    enable_mc_dropout(model)
    all_probs = []
    for _ in range(n_samples):
        logits = model(inputs)
        probs = torch.softmax(logits, dim=1)
        all_probs.append(probs)
    stacked = torch.stack(all_probs, dim=0)  # (n_samples, B, num_classes)
    mean_probs = stacked.mean(dim=0)
    std_probs = stacked.std(dim=0)
    return mean_probs, std_probs
