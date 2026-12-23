# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""Fine-tune a scan segmenter on your training data, or train one from scratch, and save it as a new
model in the project (never over the bundled base model). Needs torch and onnx (training only; the
app runs every model with onnxruntime).

    pylogdigitizer train-segmenter PROJECT --name my_model            # fine-tune the base model
    pylogdigitizer train-segmenter PROJECT --name fresh --from-scratch --steps 3000
"""
from __future__ import annotations
import datetime, json, time
import numpy as np

from pylogdigitizer import seg_models as sm

WIDTHS = (16, 32, 64, 96)
CLASS_W = (0.5, 1.0, 3.0, 1.5)


def unet(bn: bool = True, k: int = 4):
    """The segmenter U-Net (same layout as the bundled model). ``bn=False`` is the exported form, where
    batch norm is folded into the convolutions (used to load an ONNX model for fine-tuning)."""
    import torch, torch.nn as nn, torch.nn.functional as F

    def blk(i, o):
        L = [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True), nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True)]
        return nn.Sequential(*[m for m in L if bn or not isinstance(m, nn.BatchNorm2d)])

    class UNet(nn.Module):
        def __init__(s, c=WIDTHS):
            super().__init__()
            s.e = nn.ModuleList([blk(1, c[0])] + [blk(c[i], c[i + 1]) for i in range(len(c) - 1)])
            s.u = nn.ModuleList([blk(c[i + 1] + c[i], c[i]) for i in range(len(c) - 1)])
            s.h = nn.Conv2d(c[0], k, 1)

        def forward(s, x):
            f = []
            for i, b in enumerate(s.e):
                x = b(x if i == 0 else F.max_pool2d(x, 2)); f.append(x)
            for i in range(len(s.u) - 1, -1, -1):
                x = s.u[i](torch.cat([F.interpolate(x, scale_factor=2.0, mode="nearest"), f[i]], 1))
            return s.h(x)

        def convs(s):          # in the order they run (= the order of the Conv nodes in the ONNX graph)
            out = []
            for b in list(s.e) + [s.u[i] for i in range(len(s.u) - 1, -1, -1)]:
                out += [m for m in b if isinstance(m, nn.Conv2d)]
            return out + [s.h]
    return UNet()


def from_onnx(path):
    """A trainable U-Net with the weights of an exported segmenter (``bn=False`` form)."""
    import onnx, torch
    from onnx import numpy_helper
    g = onnx.load(str(path)).graph
    init = {t.name: numpy_helper.to_array(t) for t in g.initializer}
    nodes = [n for n in g.node if n.op_type == "Conv"]
    m = unet(bn=False); convs = m.convs()
    if len(nodes) != len(convs):
        raise ValueError(f"{path}: {len(nodes)} convolutions, expected {len(convs)} (not a pyLogDigitizer segmenter)")
    with torch.no_grad():
        for n, c in zip(nodes, convs):
            w, b = init[n.input[1]], init[n.input[2]]
            if tuple(w.shape) != tuple(c.weight.shape):
                raise ValueError(f"{path}: layer shape {w.shape} != {tuple(c.weight.shape)}")
            c.weight.copy_(torch.from_numpy(w.copy())); c.bias.copy_(torch.from_numpy(b.copy()))
    return m


def export_onnx(m, path) -> None:
    import torch
    m.eval().cpu()
    torch.onnx.export(m, torch.zeros(1, 1, 256, 256), str(path), input_names=["ink"], output_names=["logits"],
                      dynamic_axes={"ink": {0: "n", 2: "h", 3: "w"}, "logits": {0: "n", 2: "h", 3: "w"}},
                      opset_version=17, dynamo=False)


def tiles(samples: list[dict], n: int, size: int = 256, seed: int = 0):
    """``n`` random size x size tiles (ink, label); most of them hold curve pixels."""
    rng = np.random.default_rng(seed); X, Y = [], []
    for k in range(n):
        s = samples[rng.integers(len(samples))]; ink, lab = s["ink"], s["label"]
        H, W = ink.shape
        if H < size or W < size:          # small crops: pad with paper
            ink = np.pad(ink, ((0, max(0, size - H)), (0, max(0, size - W)))); lab = np.pad(lab, ((0, max(0, size - H)), (0, max(0, size - W))))
            H, W = ink.shape
        cy, cx = np.nonzero(lab == 2)
        if len(cy) and rng.random() < 0.8:
            i = rng.integers(len(cy)); y0 = int(np.clip(cy[i] - size // 2, 0, H - size)); x0 = int(np.clip(cx[i] - size // 2, 0, W - size))
        else:
            y0, x0 = int(rng.integers(H - size + 1)), int(rng.integers(W - size + 1))
        X.append(ink[y0:y0 + size, x0:x0 + size]); Y.append(lab[y0:y0 + size, x0:x0 + size])
    return np.stack(X), np.stack(Y)


def train_model(root, name: str, base: str = sm.BASE, from_scratch: bool = False, steps: int | None = None,
                batch: int = 8, progress=None, device: str | None = None, seed: int = 0) -> dict:
    """Train and save ``<root>/models/segmenter/<name>/model.onnx``. Fine-tunes ``base`` (default: the
    bundled model) unless ``from_scratch``. The last sample in five is held out for the scores.
    ``progress(i, n, message)`` is called while training. Returns the saved meta."""
    import torch, torch.nn.functional as F
    paths = sm.list_samples(root)
    if not paths:
        raise ValueError("no training data yet: fix a curve in the app (or add samples to training_data/segmenter/)")
    out = sm.new_model_dir(root, name)
    try:
        samples = [sm.load_sample(p) for p in paths]
        hold = samples[4::5] if len(samples) >= 5 else []
        train_s = [s for k, s in enumerate(samples) if not (len(samples) >= 5 and k % 5 == 4)]
        steps = int(steps or (3000 if from_scratch else 300))
        say = progress or (lambda *a: None)
        torch.manual_seed(seed)
        dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        m = unet(bn=True) if from_scratch else from_onnx(sm.model_path(root, base))
        m = m.to(dev).train()
        X, Y = tiles(train_s, max(64, min(2000, 8 * steps)), seed=seed)
        Xt = torch.from_numpy(X).float()[:, None]; Yt = torch.from_numpy(Y.astype(np.int64))
        w = torch.tensor(CLASS_W, device=dev)
        lr = 3e-3 if from_scratch else 2e-4
        opt = torch.optim.AdamW(m.parameters(), lr, weight_decay=1e-4)
        t0 = time.time(); losses = []
        for it in range(steps):
            i = torch.randint(0, len(Xt), (batch,)); x, y = Xt[i].to(dev), Yt[i].to(dev)
            if torch.rand(1) < 0.5:
                x, y = x.flip(-1), y.flip(-1)
            loss = F.cross_entropy(m(x), y, weight=w)
            opt.zero_grad(); loss.backward(); opt.step(); losses.append(loss.item())
            if it % 10 == 0 or it == steps - 1:
                say(it + 1, steps, f"training {name}: step {it + 1} of {steps}, loss {np.mean(losses[-10:]):.3f}")
        scores = {}
        if hold:
            Xh, Yh = tiles(hold, 32, seed=seed + 1)
            m.eval()
            with torch.no_grad():
                P = m(torch.from_numpy(Xh).float()[:, None].to(dev)).argmax(1).cpu().numpy()
            for c, n in enumerate(sm.CLASSES):
                u = ((P == c) | (Yh == c)).sum()
                scores[n] = round(float(((P == c) & (Yh == c)).sum() / u), 3) if u else None
        export_onnx(m, out / "model.onnx")
        meta = dict(name=out.name, base=None if from_scratch else base, from_scratch=bool(from_scratch), steps=steps,
                    samples=len(train_s), held_out=len(hold), iou_held_out=scores, final_loss=round(float(np.mean(losses[-20:])), 4),
                    train_s=round(time.time() - t0, 1), created=datetime.datetime.now().isoformat(timespec="seconds"))
        (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        return meta
    except BaseException:
        if not (out / "model.onnx").exists():          # a failed run leaves no half model behind
            for f in out.iterdir():
                f.unlink()
            out.rmdir()
        raise
