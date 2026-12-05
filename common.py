import copy
import json
import math
import os
import time
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from torchvision.datasets import CIFAR10

SEED = 42
EPOCHS = int(os.environ.get("EPOCHS", 40))  # env override is only for quick smoke tests
BATCH_SIZE = 128
LR = 1e-3                                   # Adams standard learning rate
VAL_PER_CLASS = 500                         # 10 classes x 500 = 5,000 validation images
CONFIG = {"seed": SEED, "epochs": EPOCHS, "batch_size": BATCH_SIZE, "lr": LR, "val_per_class": VAL_PER_CLASS}

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = Path(os.environ.get("RESULTS_DIR", ROOT / "results"))  # env override only for smoke tests
FIGURES_DIR = RESULTS_DIR / "figures"  # every chart and image grid (PNG), ready for the report
TABLES_DIR = RESULTS_DIR / "tables"    # every results table (CSV)
METRICS_DIR = RESULTS_DIR / "metrics"  # all metrics and the per epoch history of every run (JSON)
MODELS_DIR = RESULTS_DIR / "models"    # trained weights of every run 
for folder in (FIGURES_DIR, TABLES_DIR, METRICS_DIR, MODELS_DIR):
    folder.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available()
                      else "mps" if torch.backends.mps.is_available() else "cpu")


# ----------------------------------------------------------------------------- data
def load_cifar10():
    train_set = CIFAR10(DATA_DIR, train=True, download=True)
    test_set = CIFAR10(DATA_DIR, train=False, download=True)

    def to_tensors(dataset):  # uint8 (N, 32, 32, 3) -> float (N, 3, 32, 32) in [0, 1]
        images = torch.from_numpy(dataset.data).permute(0, 3, 1, 2).float().div_(255)
        return images, torch.tensor(dataset.targets)

    x, y = to_tensors(train_set)
    x_test, y_test = to_tensors(test_set)

    rng = np.random.default_rng(SEED)
    val_idx = np.concatenate([rng.permutation(np.flatnonzero(y.numpy() == c))[:VAL_PER_CLASS]
                              for c in range(len(train_set.classes))])
    is_val = torch.zeros(len(y), dtype=torch.bool)
    is_val[val_idx] = True
    x_train, y_train, x_val, y_val = x[~is_val], y[~is_val], x[is_val], y[is_val]

    mean = x_train.mean(dim=(0, 2, 3), keepdim=True)
    std = x_train.std(dim=(0, 2, 3), keepdim=True)

    def standardise(images):
        return ((images - mean) / std).to(DEVICE)

    return SimpleNamespace(
        x_train=standardise(x_train), y_train=y_train.to(DEVICE),
        x_val=standardise(x_val), y_val=y_val.to(DEVICE),
        x_test=standardise(x_test), y_test=y_test.to(DEVICE),
        classes=train_set.classes, mean=mean, std=std,
    )


def batches(x, y, batch_size, shuffle=False):
    order = torch.randperm(len(y), device=y.device) if shuffle else None
    for start in range(0, len(y), batch_size):
        idx = slice(start, start + batch_size) if order is None else order[start:start + batch_size]
        yield x[idx], y[idx]


def denormalise(images, data):
    return (images.cpu() * data.std + data.mean).clamp(0, 1)


# ----------------------------------------------------------------------------- model
def build_cnn(channels=(32, 64), dropout=0.0, num_classes=10):
    assert 1 <= len(channels) <= 5, "at most 5 poolings fit a 32x32 image"
    layers, in_channels = [], 3
    for out_channels in channels:
        layers += [nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                   nn.ReLU(), nn.MaxPool2d(2)]
        in_channels = out_channels
    side = 32 // 2 ** len(channels)
    layers.append(nn.Flatten())
    if dropout:
        layers.append(nn.Dropout(dropout))  # regularises the classifier, which holds most weights
    layers.append(nn.Linear(in_channels * side * side, num_classes))
    return nn.Sequential(*layers)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_macs(model):
    macs = 0

    def hook(layer, _inputs, output):
        nonlocal macs
        if isinstance(layer, nn.Conv2d):  # every output value needs C_in * k * k MACs
            macs += output.numel() * layer.in_channels * layer.kernel_size[0] * layer.kernel_size[1]
        else:
            macs += layer.in_features * layer.out_features

    handles = [m.register_forward_hook(hook) for m in model.modules()
               if isinstance(m, (nn.Conv2d, nn.Linear))]
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 3, 32, 32, device=next(model.parameters()).device))
    for handle in handles:
        handle.remove()
    return macs


def layer_table(model):
    rows, x = [], torch.zeros(1, 3, 32, 32)
    model = copy.deepcopy(model).cpu().eval()
    with torch.no_grad():
        for layer in model:
            x = layer(x)
            rows.append({"Layer": repr(layer), "Output shape": tuple(x.shape[1:]),
                         "Parameters": sum(p.numel() for p in layer.parameters())})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- training / evaluation
@torch.no_grad()
def evaluate(model, x, y, batch_size=1000):
    model.eval()
    loss_sum, correct = 0.0, 0
    for xb, yb in batches(x, y, batch_size):
        logits = model(xb)
        loss_sum += F.cross_entropy(logits, yb, reduction="sum").item()
        correct += (logits.argmax(1) == yb).sum().item()
    return loss_sum / len(y), correct / len(y)


@torch.no_grad()
def predict(model, x, batch_size=1000):
    model.eval()
    return torch.cat([model(x[i:i + batch_size]).argmax(1) for i in range(0, len(x), batch_size)])


def shift_images(images, dx, dy):
    _, _, height, width = images.shape
    padded = F.pad(images, (max(dx, 0), max(-dx, 0), max(dy, 0), max(-dy, 0)))
    top, left = max(-dy, 0), max(-dx, 0)
    return padded[:, :, top:top + height, left:left + width]


def shift_accuracy(model, data, shifts=(0, 1, 2, 3, 4, 6, 8)):
    accuracy = {}
    for s in shifts:
        moves = [(0, 0)] if s == 0 else [(s, 0), (-s, 0), (0, s), (0, -s)]
        accuracy[s] = 100 * float(np.mean([evaluate(model, shift_images(data.x_test, dx, dy), data.y_test)[1]
                                           for dx, dy in moves]))
    return accuracy


def run(name, build_model, data, augment=None, label=None, make_optimiser=None):
    torch.manual_seed(SEED)  # same initial weights and batch order for a given architecture
    model = build_model().to(DEVICE)
    if make_optimiser is None:
        optimiser = torch.optim.Adam(model.parameters(), lr=LR)
    else:
        optimiser = make_optimiser(model.parameters())
    history = {key: [] for key in ("train_loss", "train_acc", "val_loss", "val_acc", "epoch_time")}
    best_acc, best_epoch, best_state = -1.0, 0, None

    for epoch in range(1, EPOCHS + 1):
        model.train()
        start, loss_sum, correct = time.perf_counter(), 0.0, 0
        for x, y in batches(data.x_train, data.y_train, BATCH_SIZE, shuffle=True):
            if augment is not None:
                x = augment(x)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
        epoch_time = time.perf_counter() - start  # training time only, validation excluded

        n = len(data.y_train)
        val_loss, val_acc = evaluate(model, data.x_val, data.y_val)
        for key, value in (("train_loss", loss_sum / n), ("train_acc", correct / n),
                           ("val_loss", val_loss), ("val_acc", val_acc), ("epoch_time", epoch_time)):
            history[key].append(value)
        if val_acc > best_acc:
            best_acc, best_epoch, best_state = val_acc, epoch, copy.deepcopy(model.state_dict())
        print(f"{name} | epoch {epoch:2d}/{EPOCHS} | train loss {loss_sum / n:.3f} acc {correct / n:.3f}"
              f" | val loss {val_loss:.3f} acc {val_acc:.3f} | {epoch_time:5.1f}s"
              + ("  <- best so far" if best_epoch == epoch else ""))

    last_epoch = {}
    for split in ("train", "test"):
        last_epoch[f"{split}_loss"], last_epoch[f"{split}_acc"] = evaluate(
            model, getattr(data, f"x_{split}"), getattr(data, f"y_{split}"))
    model.load_state_dict(best_state)
    result = {"name": name, "label": label or name, "config": CONFIG, "augment": augment is not None,
              "optimiser": f"{type(optimiser).__name__} (lr={optimiser.defaults['lr']})",
              "params": count_params(model), "macs": count_macs(model),
              "best_epoch": best_epoch, "history": history, "last_epoch": last_epoch}
    for split in ("train", "val", "test"):
        result[f"{split}_loss"], result[f"{split}_acc"] = evaluate(
            model, getattr(data, f"x_{split}"), getattr(data, f"y_{split}"))
    result["test_confusion"] = confusion_matrix(data.y_test, predict(model, data.x_test)).tolist()

    (METRICS_DIR / f"{name}.json").write_text(json.dumps(result, indent=1))
    torch.save(model.state_dict(), MODELS_DIR / f"{name}.pt")  # weights of the selected epoch
    print(f"{name}: selected epoch {best_epoch} | train acc {result['train_acc']:.4f}"
          f" | val acc {result['val_acc']:.4f} | test acc {result['test_acc']:.4f}"
          f" | {result['params']:,} params")
    return model, result


def load_weights(build_model, name):
    model = build_model().to(DEVICE)
    model.load_state_dict(torch.load(MODELS_DIR / f"{name}.pt", map_location=DEVICE, weights_only=True))
    return model.eval()


def load_result(name):
    path = METRICS_DIR / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run the notebook that trains '{name}' first (see README).")
    result = json.loads(path.read_text())
    if result["config"] != CONFIG:
        raise ValueError(f"{path} was trained with {result['config']} but the current settings are "
                         f"{CONFIG} - re-run that notebook so the comparison is fair.")
    return result


def confusion_matrix(y_true, y_pred, num_classes=10):
    return torch.bincount(y_true * num_classes + y_pred, minlength=num_classes ** 2) \
        .reshape(num_classes, num_classes).cpu()


def summary_table(results):
    rows = [{
        "Model": r["label"],
        "Parameters": r["params"],
        "MMACs / image": r["macs"] / 1e6,
        "Best epoch": r["best_epoch"],
        "Final train loss": r["history"]["train_loss"][-1],
        "Train acc (%)": 100 * r["train_acc"],
        "Val acc (%)": 100 * r["val_acc"],
        "Test acc (%)": 100 * r["test_acc"],
        "Train-test gap (pp)": 100 * (r["train_acc"] - r["test_acc"]),
        "Time / epoch (s)": float(np.mean(r["history"]["epoch_time"])),
    } for r in results]
    return pd.DataFrame(rows).set_index("Model").round(2)


# ----------------------------------------------------------------------------- plotting
# Validated colour-blind-safe categorical order; colour follows the run, never its rank.
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK_2, MUTED = "#0b0b0b", "#52514e", "#898781"
SEQUENTIAL = LinearSegmentedColormap.from_list(  # single-hue light -> dark blue ramp
    "blues", ["#ffffff", "#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#104281", "#0d366b"])

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 10,
    "axes.prop_cycle": plt.cycler(color=PALETTE), "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c3c2b7",
    "axes.labelcolor": INK_2, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": "#e1e0d9", "grid.linewidth": 0.6,
    "lines.linewidth": 2, "lines.markersize": 6, "legend.frameon": False,
})


def save_figure(fig, filename):
    if filename:
        fig.savefig(FIGURES_DIR / filename)


def save_table(table, filename):
    table.to_csv(TABLES_DIR / filename)
    return table


def plot_history(results, title, filename=None, legend_loc="lower right", colors=None):
    colors = colors or PALETTE
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(11, 4))
    for color, r in zip(colors, results):
        h = r["history"]
        epochs = range(1, len(h["train_loss"]) + 1)
        ax_loss.plot(epochs, h["train_loss"], "--", color=color)
        ax_loss.plot(epochs, h["val_loss"], color=color)
        ax_acc.plot(epochs, [100 * a for a in h["train_acc"]], "--", color=color)
        ax_acc.plot(epochs, [100 * a for a in h["val_acc"]], color=color)
        ax_acc.plot(r["best_epoch"], 100 * h["val_acc"][r["best_epoch"] - 1], "o", color=color, markersize=7)
    ax_loss.set(xlabel="Epoch", ylabel="Cross-entropy loss", title="Loss")
    ax_acc.set(xlabel="Epoch", ylabel="Accuracy (%)", title="Accuracy")
    handles = [Line2D([], [], color=INK_2, ls="--", label="training"),
               Line2D([], [], color=INK_2, label="validation")]
    if len(results) > 1:
        handles = [Line2D([], [], color=c, lw=6, label=r["label"]) for c, r in zip(colors, results)] + handles
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    if legend_loc == "below":
        fig.legend(handles=handles, loc="upper center", ncols=len(handles), bbox_to_anchor=(0.5, 0.0))
    else:
        ax_acc.legend(handles=handles, loc=legend_loc)
    save_figure(fig, filename)
    plt.show()


def plot_accuracy_bars(results, title, filename=None):
    splits = (("train", "training", "#86b6ef"), ("val", "validation", "#3987e5"), ("test", "test", "#104281"))
    fig, ax = plt.subplots(figsize=(2.2 * len(results) + 2, 4.2))
    positions, bar_width = np.arange(len(results)), 0.26
    for k, (split, name, color) in enumerate(splits):
        ax.bar(positions + (k - 1) * bar_width, [100 * r[f"{split}_acc"] for r in results],
               bar_width * 0.92, color=color, label=name)
    for i, r in enumerate(results):
        top = 100 * max(r["train_acc"], r["val_acc"], r["test_acc"])
        ax.text(i, top + 2, f"test {100 * r['test_acc']:.1f}%\ngap {100 * (r['train_acc'] - r['test_acc']):.1f} pp",
                ha="center", va="bottom", fontsize=9, color=INK)
    ax.set(xticks=positions, ylabel="Accuracy (%)", ylim=(0, 118), title=title)
    ax.set_xticklabels([r["label"] for r in results])
    ax.grid(axis="x", visible=False)
    ax.legend(ncols=3, loc="upper left")
    save_figure(fig, filename)
    plt.show()


def plot_confusion(confusion, classes, title, filename=None):
    counts = np.asarray(confusion, dtype=float)
    percent = 100 * counts / counts.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    image = ax.imshow(percent, cmap=SEQUENTIAL, vmin=0, vmax=100)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{percent[i, j]:.0f}", ha="center", va="center", fontsize=8,
                    color="white" if percent[i, j] > 55 else INK)
    ax.set(xticks=range(len(classes)), yticks=range(len(classes)), xlabel="Predicted class",
           ylabel="True class", title=title)
    ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticklabels(classes)
    ax.grid(False)
    fig.colorbar(image, ax=ax, label="% of the true class")
    save_figure(fig, filename)
    plt.show()


def show_images(images, titles=None, ncols=10, filename=None):
    nrows = math.ceil(len(images) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(1.25 * ncols, 1.35 * nrows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for i, (ax, image) in enumerate(zip(axes.flat, images)):
        image = image.detach().cpu()
        if image.ndim == 3:
            ax.imshow(image.permute(1, 2, 0).clamp(0, 1).numpy())
        else:
            ax.imshow(image.numpy(), cmap=SEQUENTIAL)
        if titles:
            ax.set_title(titles[i], fontsize=8)
    fig.tight_layout()
    save_figure(fig, filename)
    plt.show()


if __name__ == "__main__":
    assert count_params(build_cnn()) == 896 + 18_496 + 40_970                      # 3 trainable layers
    assert sum(isinstance(m, (nn.Conv2d, nn.Linear)) for m in build_cnn().modules()) == 3
    assert count_macs(build_cnn((32,))) == 32 * 32 * 32 * 3 * 9 + 32 * 16 * 16 * 10
    assert build_cnn((8, 8, 8, 8, 8))(torch.zeros(2, 3, 32, 32)).shape == (2, 10)  # deepest variant fits
    y = torch.tensor([0, 1, 1, 2])
    assert confusion_matrix(y, torch.tensor([0, 1, 2, 2]), 3).tolist() == [[1, 0, 0], [0, 1, 1], [0, 0, 1]]
    seen = torch.cat([b for _, b in batches(torch.zeros(10, 1), torch.arange(10), 3, shuffle=True)])
    assert sorted(seen.tolist()) == list(range(10))                          # every sample once per epoch
    img = torch.arange(16.0).view(1, 1, 4, 4)
    moved = shift_images(img, 1, 0)                                          # one pixel to the right
    assert moved[0, 0, :, 0].eq(0).all() and torch.equal(moved[0, 0, :, 1:], img[0, 0, :, :3])
    assert torch.equal(shift_images(shift_images(img, 0, -2), 0, 2)[0, 0, 2:], img[0, 0, 2:])  # up then down
    print("common.py self-check passed")
