# builds model from config + helpers for optimizer and param counts

from torch import nn

from src.models.backbone import ResNet18Backbone
from src.models.heads import GRUModel, MeanPoolModel, SingleFrameModel


def build_model(cfg: dict) -> nn.Module:
    m = cfg["model"]
    backbone = ResNet18Backbone(m["pretrained"], m["freeze_backbone"])

    # every model gets backbone with the same init
    if m["name"] == "single_frame":
        return SingleFrameModel(backbone, m["num_classes"], m["dropout"])
    
    if m["name"] == "mean_pool":
        return MeanPoolModel(backbone, m["num_classes"], m["dropout"])
    
    if m["name"] in ("gru", "gru_shuffled"):
        return GRUModel(backbone, m["num_classes"], m["gru_hidden"], m["dropout"],
                        shuffle_train=m["name"] == "gru_shuffled")
    
    raise ValueError(f"unknown model: {m['name']}")


def get_param_groups(model, lr_backbone: float, lr_head: float, weight_decay: float) -> list[dict]:
    backbone, head = [], []

    for name, p in model.named_parameters():
        if not p.requires_grad:  # skip frozen params
            continue
        if name.startswith("backbone."):
            backbone.append(p)  # pretrained backbone -> small lr
        else:
            head.append(p)  # new head -> bigger lr

    return [
        {"params": backbone, "lr": lr_backbone, "weight_decay": weight_decay},
        {"params": head, "lr": lr_head, "weight_decay": weight_decay},
    ]


def count_parameters(model) -> dict:
    # total and trainable param counts, split into backbone and head
    backbone_ids = {id(p) for p in model.backbone.parameters()}
    counts = {"backbone_total": 0, "backbone_trainable": 0, "head_total": 0, "head_trainable": 0}

    for p in model.parameters():
        part = "backbone" if id(p) in backbone_ids else "head"
        counts[f"{part}_total"] += p.numel()
        if p.requires_grad:
            counts[f"{part}_trainable"] += p.numel()

    counts["total"] = counts["backbone_total"] + counts["head_total"]
    counts["trainable"] = counts["backbone_trainable"] + counts["head_trainable"]
    
    return counts
