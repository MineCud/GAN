"""Training utilities: device, checkpoints, visualization, WGAN-GP."""

import json
from pathlib import Path
from typing import Dict, List, Optional, Union

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import yaml
from torch.utils.tensorboard import SummaryWriter

# Use a font that supports Chinese labels in reports (fallback to default).
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load_config(config_path: Union[str, Path]) -> Dict:
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_device(device_name: str) -> torch.device:
    if device_name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def save_checkpoint(
    path: Path,
    generator: nn.Module,
    discriminator: nn.Module,
    optimizer_g: torch.optim.Optimizer,
    optimizer_d: torch.optim.Optimizer,
    epoch: int,
    config: Dict,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "generator": generator.state_dict(),
            "discriminator": discriminator.state_dict(),
            "optimizer_g": optimizer_g.state_dict(),
            "optimizer_d": optimizer_d.state_dict(),
            "config": config,
        },
        path,
    )


def load_checkpoint(
    path: Path,
    generator: nn.Module,
    discriminator: Optional[nn.Module] = None,
    optimizer_g: Optional[torch.optim.Optimizer] = None,
    optimizer_d: Optional[torch.optim.Optimizer] = None,
    device: Optional[torch.device] = None,
) -> Dict:
    checkpoint = torch.load(path, map_location=device or "cpu", weights_only=False)
    generator.load_state_dict(checkpoint["generator"])
    if discriminator is not None and "discriminator" in checkpoint:
        discriminator.load_state_dict(checkpoint["discriminator"])
    if optimizer_g is not None and "optimizer_g" in checkpoint:
        optimizer_g.load_state_dict(checkpoint["optimizer_g"])
    if optimizer_d is not None and "optimizer_d" in checkpoint:
        optimizer_d.load_state_dict(checkpoint["optimizer_d"])
    return checkpoint


def save_image_grid(
    images: torch.Tensor,
    path: Path,
    nrow: int = 8,
    title: Optional[str] = None,
) -> None:
    """Save a grid of images in [-1, 1] range."""
    path.parent.mkdir(parents=True, exist_ok=True)
    images = images.detach().cpu()
    images = (images + 1) / 2
    images = images.clamp(0, 1)

    n = images.size(0)
    ncol = min(nrow, n)
    nrows = (n + ncol - 1) // ncol

    fig, axes = plt.subplots(nrows, ncol, figsize=(ncol * 1.2, nrows * 1.2))
    if nrows == 1 and ncol == 1:
        axes = [[axes]]
    elif nrows == 1:
        axes = [axes]
    elif ncol == 1:
        axes = [[ax] for ax in axes]

    for idx in range(nrows * ncol):
        r, c = divmod(idx, ncol)
        ax = axes[r][c]
        ax.axis("off")
        if idx < n:
            img = images[idx].permute(1, 2, 0).numpy()
            ax.imshow(img)
        else:
            ax.set_visible(False)

    if title:
        fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def compute_gradient_penalty(
    discriminator: nn.Module,
    real: torch.Tensor,
    fake: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    batch_size = real.size(0)
    alpha = torch.rand(batch_size, 1, 1, 1, device=device)
    interpolates = (alpha * real + (1 - alpha) * fake).requires_grad_(True)
    d_interpolates = discriminator(interpolates)
    gradients = torch.autograd.grad(
        outputs=d_interpolates,
        inputs=interpolates,
        grad_outputs=torch.ones_like(d_interpolates),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    gradients = gradients.view(batch_size, -1)
    return ((gradients.norm(2, dim=1) - 1) ** 2).mean()


def create_writer(log_dir: Path) -> SummaryWriter:
    log_dir.mkdir(parents=True, exist_ok=True)
    return SummaryWriter(log_dir=str(log_dir))


def save_loss_history(path: Path, history: Dict[str, List[float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


def load_loss_history(path: Union[str, Path]) -> Dict[str, List[float]]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def plot_loss_curves(
    history: Dict[str, List[float]],
    output_path: Path,
    loss_type: str = "dcgan",
    title: Optional[str] = None,
    dpi: int = 300,
) -> None:
    """Save publication-ready G/D loss curves for reports."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    epochs = history.get("epoch", list(range(1, len(history["d_loss"]) + 1)))
    d_loss = history["d_loss"]
    g_loss = history["g_loss"]

    loss_label = "BCEWithLogits" if loss_type == "dcgan" else "Wasserstein + GP"
    fig_title = title or f"GAN 训练损失曲线 ({loss_label})"

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, d_loss, color="#E74C3C", linewidth=2, label="判别器损失 (D)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Discriminator Loss")
    axes[0].set_title("判别器损失")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, g_loss, color="#3498DB", linewidth=2, label="生成器损失 (G)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Generator Loss")
    axes[1].set_title("生成器损失")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.suptitle(fig_title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    # Combined view for slides that prefer a single chart
    combined_path = output_path.with_name(output_path.stem + "_combined" + output_path.suffix)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(epochs, d_loss, color="#E74C3C", linewidth=2, label="判别器损失 (D)")
    ax.plot(epochs, g_loss, color="#3498DB", linewidth=2, label="生成器损失 (G)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(fig_title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(combined_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
