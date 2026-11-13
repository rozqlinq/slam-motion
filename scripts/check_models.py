# checks that 4 models do what we expect
# python -m scripts.check_models [--pretrained]

import argparse

import torch
from torch import nn

from src.models.build import build_model, count_parameters

parser = argparse.ArgumentParser()
parser.add_argument("--pretrained", action="store_true")
args = parser.parse_args()

B, T = 2, 8

def make(name, dropout=0.3, freeze=False):
    return build_model({"model": {"name": name, "num_classes": 7, "dropout": dropout,
                                  "gru_hidden": 256, "pretrained": args.pretrained,
                                  "freeze_backbone": freeze}})

def check(name, ok):
    print("Pass" if ok else "Fail", name)

torch.manual_seed(0)
x = torch.randn(B, T, 3, 224, 224)    # fake clip batch
perm = torch.tensor([3, 0, 6, 1, 7, 2, 5, 4])
x_perm = x[:, perm]   # frames in diff order

with torch.no_grad():
    # output shape + param counts
    for name in ["single_frame", "mean_pool", "gru", "gru_shuffled"]:
        model = make(name).eval()
        out = model(x[:, :1] if name == "single_frame" else x)
        check(f"{name} output shape (2, 7)", out.shape == (2, 7))
        c = count_parameters(model)
        print(f"     backbone {c['backbone_total']:,}  head {c['head_total']:,}")

    # mean pool ignores order
    model = make("mean_pool").eval()
    check("mean_pool order-invariant", torch.allclose(model(x), model(x_perm), atol=1e-5))

    # gru uses order
    model = make("gru").eval()
    check("gru order-sensitive", not torch.allclose(model(x), model(x_perm), atol=1e-5))

    # shuffled gru shuffles only in training  
    model = make("gru_shuffled", dropout=0.0)
    check("gru_shuffled differs in train()", not torch.equal(model.train()(x), model(x)))
    check("gru_shuffled identical in eval()", torch.equal(model.eval()(x), model(x)))

# frozen backbone
model = make("gru", freeze=True).train()
check("frozen: no grads", all(not p.requires_grad for p in model.backbone.parameters()))
check("frozen: BatchNorm stays in eval",
      all(not m.training for m in model.backbone.modules() if isinstance(m, nn.BatchNorm2d)))
