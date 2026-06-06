"""Train DCGAN / WGAN-GP on anime face dataset."""

import argparse
import sys
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.nn import functional as F
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import AnimeFaceDataset
from src.models.discriminator import Discriminator, weights_init as d_weights_init
from src.models.generator import Generator, weights_init as g_weights_init
from src.perceptual_loss import PerceptualLoss
from src.utils import (
    compute_gradient_penalty,
    create_writer,
    load_config,
    plot_loss_curves,
    resolve_device,
    save_checkpoint,
    save_image_grid,
    save_loss_history,
)


def add_instance_noise(images: torch.Tensor, std: float) -> torch.Tensor:
    if std <= 0:
        return images
    return images + torch.randn_like(images) * std


def get_instance_noise_std(config: dict, epoch: int) -> float:
    base_std = config.get("instance_noise_std", 0.0)
    if base_std <= 0:
        return 0.0
    decay_epochs = config.get("instance_noise_decay_epochs", 50)
    if epoch >= decay_epochs:
        return 0.0
    return base_std * (1.0 - epoch / decay_epochs)

def color_stats_loss(fake, real):
    """约束均值和方差"""
    fake_mean = fake.mean(dim=[0, 2, 3])
    real_mean = real.mean(dim=[0, 2, 3])
    fake_std = fake.std(dim=[0, 2, 3])
    real_std = real.std(dim=[0, 2, 3])

    return F.mse_loss(fake_mean, real_mean) + F.mse_loss(fake_std, real_std)

# 效果：解决灰色问题，同时改善色彩饱和度

def apply_lr_decay(optimizer_g, optimizer_d, config: dict, epoch: int) -> None:
    decay_epoch = config.get("lr_decay_epoch")
    if decay_epoch is None or epoch != decay_epoch:
        return
    gamma = config.get("lr_decay_gamma", 0.5)
    for opt in (optimizer_g, optimizer_d):
        for pg in opt.param_groups:
            pg["lr"] *= gamma
    print(f"Learning rate decayed by {gamma} at epoch {epoch}")


def train_epoch_dcgan(
    generator: Generator,
    discriminator: Discriminator,
    dataloader: DataLoader,
    optimizer_g: torch.optim.Optimizer,
    optimizer_d: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    latent_dim: int,
    label_real: float,
    label_fake: float,
    noise_std: float,
    lambda_color: float,
    lambda_perceptual: float,
    perceptual_loss: Optional[PerceptualLoss],
) -> Tuple[float, float]:
    d_loss_sum = 0.0
    g_loss_sum = 0.0
    n_batches = 0

    for real in dataloader:
        batch_size = real.size(0)
        real = real.to(device)
        real_noisy = add_instance_noise(real, noise_std)

#开始训练判别器
        discriminator.zero_grad()
        label_real_t = torch.full((batch_size,), label_real, device=device)
        label_fake_t = torch.full((batch_size,), label_fake, device=device)

        output_real = discriminator(real_noisy)
        loss_d_real = criterion(output_real, label_real_t)

        noise = torch.randn(batch_size, latent_dim, 1, 1, device=device)
        fake = generator(noise)
        fake_noisy = add_instance_noise(fake.detach(), noise_std)
        output_fake = discriminator(fake_noisy)
        loss_d_fake = criterion(output_fake, label_fake_t)

        loss_d = loss_d_real + loss_d_fake
        loss_d.backward()
        optimizer_d.step()

#开始训练生成器
        generator.zero_grad()
        output_fake = discriminator(add_instance_noise(fake, noise_std))
        loss_g = criterion(output_fake, label_real_t)

        if lambda_color > 0:
            loss_g = loss_g + lambda_color * color_stats_loss(fake, real)
        if lambda_perceptual > 0 and perceptual_loss is not None:
            loss_g = loss_g + lambda_perceptual * perceptual_loss(fake, real)

        loss_g.backward()
        optimizer_g.step()

        d_loss_sum += loss_d.item()
        g_loss_sum += loss_g.item()
        n_batches += 1

    return d_loss_sum / n_batches, g_loss_sum / n_batches

#WGAN训练过程
def train_epoch_wgan_gp(
    generator: Generator,
    discriminator: Discriminator,
    dataloader: DataLoader,
    optimizer_g: torch.optim.Optimizer,
    optimizer_d: torch.optim.Optimizer,
    device: torch.device,
    latent_dim: int,
    n_critic: int,
    lambda_gp: float,
    noise_std: float,
    lambda_color: float,
    lambda_perceptual: float,
    perceptual_loss: Optional[PerceptualLoss],
) -> Tuple[float, float]:
    d_loss_sum = 0.0
    g_loss_sum = 0.0
    n_d = 0
    n_g = 0

    for real in dataloader:
        batch_size = real.size(0)
        real = real.to(device)
        real_noisy = add_instance_noise(real, noise_std)

        for _ in range(n_critic):
            discriminator.zero_grad()
            noise = torch.randn(batch_size, latent_dim, 1, 1, device=device)
            fake = generator(noise)
            fake_noisy = add_instance_noise(fake.detach(), noise_std)

            loss_d = (
                discriminator(fake_noisy).mean()
                - discriminator(real_noisy).mean()
                + lambda_gp * compute_gradient_penalty(
                    discriminator, real, fake.detach(), device
                )
            )
            loss_d.backward()
            optimizer_d.step()
            d_loss_sum += loss_d.item()
            n_d += 1

        generator.zero_grad()
        noise = torch.randn(batch_size, latent_dim, 1, 1, device=device)
        fake = generator(noise)
        loss_g = -discriminator(fake).mean()
        if lambda_color > 0:
            loss_g = loss_g + lambda_color * color_stats_loss(fake, real)
        if lambda_perceptual > 0 and perceptual_loss is not None:
            loss_g = loss_g + lambda_perceptual * perceptual_loss(fake, real)
        loss_g.backward()
        optimizer_g.step()
        g_loss_sum += loss_g.item()
        n_g += 1

    return d_loss_sum / max(n_d, 1), g_loss_sum / max(n_g, 1)


def should_save_best(
    epoch: int,
    d_loss: float,
    g_loss: float,
    best_score: float,
    loss_type: str,
    best_d_loss_min: float,
    warmup_epochs: int,
) -> Tuple[bool, float]:
    """Lower score is better. Skip early epochs where loss is misleading."""
    if epoch < warmup_epochs:
        return False, best_score

    if loss_type == "dcgan" and d_loss < best_d_loss_min:
        return False, best_score

    if loss_type == "dcgan":
        balance_penalty = abs(d_loss - 0.5) * 2.0
        score = g_loss + balance_penalty
    else:
        score = g_loss

    if score < best_score:
        return True, score
    return False, best_score


def train(config_path: Path) -> None:
    config = load_config(config_path)
    device = resolve_device(config.get("device", "cuda"))
    print(f"Using device: {device}")

    data_dir = PROJECT_ROOT / config["data_processed"]
    dataset = AnimeFaceDataset(
        data_dir,
        image_size=config["image_size"],
        augment=config.get("augment", True),
    )
    print(f"Dataset size: {len(dataset)}, augment={config.get('augment', True)}")

    dataloader = DataLoader(
        dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=config.get("num_workers", 2),
        pin_memory=device.type == "cuda",
        drop_last=True,
    )

    latent_dim = config["latent_dim"]
    image_size = config["image_size"]
    loss_type = config.get("loss_type", "dcgan")
    use_sn = config.get("use_spectral_norm", True)

    generator = Generator(latent_dim, image_size).to(device)
    discriminator = Discriminator(image_size, use_spectral_norm=use_sn).to(device)
    generator.apply(g_weights_init)
    discriminator.apply(d_weights_init)

    lr_g = config.get("lr_g", config["lr"])
    lr_d = config.get("lr_d", config["lr"])
    beta1 = config.get("beta1", 0.5)

    optimizer_g = torch.optim.Adam(
        generator.parameters(), lr=lr_g, betas=(beta1, 0.999)
    )
    optimizer_d = torch.optim.Adam(
        discriminator.parameters(), lr=lr_d, betas=(beta1, 0.999)
    )

    criterion = nn.BCEWithLogitsLoss() if loss_type == "dcgan" else None

    checkpoints_dir = PROJECT_ROOT / config["checkpoints"]
    samples_dir = PROJECT_ROOT / config["samples"]
    logs_dir = PROJECT_ROOT / config["logs"]
    figures_dir = PROJECT_ROOT / config.get("figures", "outputs/figures")
    writer = create_writer(logs_dir)

    loss_history = {"epoch": [], "d_loss": [], "g_loss": []}
    loss_json_path = logs_dir / "loss_history.json"
    loss_plot_path = figures_dir / "loss_curve.png"

    fixed_noise = torch.randn(64, latent_dim, 1, 1, device=device)
    best_score = float("inf")
    label_real = config.get("label_real", 0.9)
    label_fake = config.get("label_fake", 0.1)
    best_d_loss_min = config.get("best_d_loss_min", 0.15)
    warmup_epochs = config.get("best_warmup_epochs", 20)
    lambda_color = config.get("lambda_color", 0.1)
    lambda_perceptual = config.get("lambda_perceptual", 0.0)
    perceptual_loss = None
    if lambda_perceptual > 0:
        perceptual_loss = PerceptualLoss(device)
        print(f"Perceptual loss enabled (lambda={lambda_perceptual})")

    for epoch in range(1, config["epochs"] + 1):
        apply_lr_decay(optimizer_g, optimizer_d, config, epoch)
        noise_std = get_instance_noise_std(config, epoch)

        if loss_type == "wgan_gp":
            d_loss, g_loss = train_epoch_wgan_gp(
                generator,
                discriminator,
                dataloader,
                optimizer_g,
                optimizer_d,
                device,
                latent_dim,
                config.get("n_critic", 5),
                config.get("lambda_gp", 10),
                noise_std,
                lambda_color,
                lambda_perceptual,
                perceptual_loss,
            )
        else:
            d_loss, g_loss = train_epoch_dcgan(
                generator,
                discriminator,
                dataloader,
                optimizer_g,
                optimizer_d,
                criterion,
                device,
                latent_dim,
                label_real,
                label_fake,
                noise_std,
                lambda_color,
                lambda_perceptual,
                perceptual_loss,
            )

        writer.add_scalar("Loss/Discriminator", d_loss, epoch)
        writer.add_scalar("Loss/Generator", g_loss, epoch)
        writer.add_scalar("Train/instance_noise_std", noise_std, epoch)
        print(
            f"Epoch [{epoch}/{config['epochs']}] D_loss: {d_loss:.4f} G_loss: {g_loss:.4f}"
            + (f" noise_std: {noise_std:.3f}" if noise_std > 0 else "")
        )

        loss_history["epoch"].append(epoch)
        loss_history["d_loss"].append(d_loss)
        loss_history["g_loss"].append(g_loss)
        save_loss_history(loss_json_path, loss_history)
        plot_loss_curves(loss_history, loss_plot_path, loss_type=loss_type)

        save_best, best_score = should_save_best(
            epoch, d_loss, g_loss, best_score, loss_type, best_d_loss_min, warmup_epochs
        )
        if save_best:
            save_checkpoint(
                checkpoints_dir / "best.pth",
                generator,
                discriminator,
                optimizer_g,
                optimizer_d,
                epoch,
                config,
            )
            print(f"  -> Saved best checkpoint (score={best_score:.4f})")

        if epoch % config.get("sample_interval", 5) == 0 or epoch == 1:
            generator.eval()
            samples = generator(fixed_noise)
            generator.train()
            save_image_grid(
                samples,
                samples_dir / f"epoch_{epoch:04d}.png",
                nrow=8,
                title=f"Epoch {epoch}",
            )

        if epoch % config.get("save_interval", 10) == 0 or epoch == config["epochs"]:
            save_checkpoint(
                checkpoints_dir / f"epoch_{epoch:04d}.pth",
                generator,
                discriminator,
                optimizer_g,
                optimizer_d,
                epoch,
                config,
            )
            save_checkpoint(
                checkpoints_dir / "latest.pth",
                generator,
                discriminator,
                optimizer_g,
                optimizer_d,
                epoch,
                config,
            )

    writer.close()
    print(f"Training complete. Loss curves saved to {loss_plot_path}")
    print(f"Best checkpoint: {checkpoints_dir / 'best.pth'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train anime avatar GAN")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config_wgan.yaml",
        help="Path to config file",
    )
    args = parser.parse_args()
    config_path = args.config if args.config.is_absolute() else PROJECT_ROOT / args.config
    train(config_path)


if __name__ == "__main__":
    main()
