# Anime Avatar GAN

从零训练 DCGAN / WGAN-GP 生成动漫头像。使用 PyTorch + CUDA，数据集来自 HuggingFace [huggan/anime-faces](https://huggingface.co/datasets/huggan/anime-faces)（约 21k 张，64×64）。

## 环境

```bash
conda activate Pytorch   # 或你的 PyTorch 环境名
pip install -r requirements.txt
```

PyTorch 与 torchvision 需已在本地安装（含 CUDA 支持）。本项目在 Python 3.8+ 下测试通过。

若自动下载失败，任选其一：

```powershell
# 方式 A：使用国内镜像（脚本会自动尝试 hf-mirror.com）
python scripts/download_data.py

# 方式 B：手动下载 data.zip 后解压
# 打开 https://hf-mirror.com/datasets/huggan/anime-faces/tree/main
# 下载 data.zip（约 918 MB），然后：
python scripts/download_data.py --zip D:\path\to\data.zip
```

## 快速开始

```bash
# 1. 下载数据集
python scripts/download_data.py

# 2. 数据清洗（推荐：人脸检测 + 规则过滤，改善五官分布）
python scripts/clean_data.py --config config_wgan.yaml
# 或仅规则过滤、不做人脸检测：
# python scripts/clean_data.py --no-face-detect

# 2b. 可选：简单预处理（无清洗）
# python scripts/preprocess.py

# 3. 训练（推荐 WGAN-GP 配置，更稳定）
python src/train.py --config config_wgan.yaml
# 或使用默认 DCGAN：
# python src/train.py --config config.yaml

# 4. 查看训练曲线与损失图（汇报用）
tensorboard --logdir outputs/logs
# 损失曲线 PNG（训练时自动生成，也可手动重绘）：
python scripts/plot_loss.py
# 输出：outputs/figures/loss_curve.png（双子图）
#       outputs/figures/loss_curve_combined.png（合并图）

# 5. 生成头像（优先用 best.pth，通常比 latest 更好）
python src/generate.py --checkpoint outputs/checkpoints/best.pth --num_images 64 --grid 8 --seed 42
```

## 推荐训练配置（效果优化）

若 100–200 epoch 后效果仍模糊，**不是单纯 epoch 不够**，常见原因是判别器过强。建议：

```bash
python src/train.py --config config_wgan.yaml
```

[`config_wgan.yaml`](config_wgan.yaml) 已调优：WGAN-GP（无 SN）、TTUR（`lr_g=2×lr_d`）、`batch_size=64`、`n_critic=3`、`color_stats_loss`、`best_warmup_epochs=20`、数据增强。

对比实验可用 [`config_wgan_sn.yaml`](config_wgan_sn.yaml)（开启 Spectral Norm）。

### 实验顺序（汇报消融用）

| 实验 | 配置 | 目的 |
|------|------|------|
| 1 | `config_wgan.yaml` | 提升训练稳定性 |
| 2 | 在 wgan 基础上 `image_size: 128`, `batch_size: 32` | 提高清晰度（需重新 preprocess） |
| 3 | 对比 `latest.pth` vs `best.pth` 生成图 | 选最佳汇报样张 |

### 如何判断训练是否正常

**看 sample 图，不要只看 loss 数值。**

| 现象 | 含义 | 建议 |
|------|------|------|
| `outputs/samples/epoch_*.png` 五官逐渐清晰 | 正常 | 继续训练 |
| 后期 D_loss 长期 &lt; 0.1，G_loss 回升，图变模糊/雷同 | 判别器过强 | 用 `config_wgan.yaml` 或减小 `lr_d` |
| 所有生成脸几乎相同 | Mode collapse | `loss_type: wgan_gp` |
| loss 震荡剧烈 | 不稳定 | 减小 `batch_size`，启用 `instance_noise_std` |

**DCGAN**：健康时 D_loss 约在 0.3–0.7 波动；若长期 &lt; 0.1 说明 D 过强。

**WGAN-GP**：D/G loss 数值与 DCGAN 不可直接对比，以 sample 质量为准。

### 汇报用固定对比图

```bash
# 同一随机种子，便于前后对比
python src/generate.py --checkpoint outputs/checkpoints/best.pth --seed 42 --output outputs/samples/report_best.png
python src/generate.py --checkpoint outputs/checkpoints/epoch_0050.pth --seed 42 --output outputs/samples/report_epoch50.png
```

## 项目结构

```
├── config.yaml           # 超参数
├── scripts/
│   ├── download_data.py  # 下载 HuggingFace 数据集
│   └── preprocess.py     # 裁剪、缩放、过滤
├── src/
│   ├── models/           # Generator / Discriminator
│   ├── dataset.py
│   ├── train.py
│   ├── generate.py
│   └── utils.py
├── data/raw/             # 原始图片
├── data/processed/       # 预处理后图片
└── outputs/              # checkpoints、samples、logs
```

## 配置说明

编辑 `config.yaml` 可调整：

| 参数 | 默认 | 说明 |
|------|------|------|
| `image_size` | 64 | 训练图像尺寸 |
| `batch_size` | 128 | 批大小，OOM 时可减小 |
| `epochs` | 100 | 训练轮数 |
| `loss_type` | dcgan | 改为 `wgan_gp` 可提升稳定性 |
| `use_spectral_norm` | true | 判别器 Spectral Norm（更稳） |
| `augment` | true | 随机翻转 + 颜色抖动 |
| `lr_decay_epoch` | 50 | 该 epoch 学习率减半 |
| `best_d_loss_min` | 0.15 | DCGAN 时 D 低于此值不存 best |
| `best_warmup_epochs` | 20 | 前 N epoch 不存 best（避免早期噪声图） |
| `lambda_color` | 0.1 | 色彩统计损失权重（改善发灰） |
| `lambda_perceptual` | 0.01 | VGG 感知损失权重（改善五官/轮廓，0 关闭） |
| `lr_g` / `lr_d` | - | TTUR 分离学习率，G 可高于 D |
| `sample_interval` | 5 | 每 N epoch 保存 sample 图 |

## 效果预期

- **50 epoch**：可辨认的模糊人脸轮廓
- **100 epoch**：细节明显改善

RTX 3060 / 64×64 / batch 128 约 1–2 小时完成 100 epoch。

## 数据清洗说明

[`scripts/clean_data.py`](scripts/clean_data.py) 从 `data/raw` 生成 `data/processed_clean/`：

| 步骤 | 说明 |
|------|------|
| 规则过滤 | 过暗/过亮、低对比、过糊、长宽比异常 |
| 人脸检测 | OpenCV + `lbpcascade_animeface`，剔除无脸/脸过小/脸偏心 |
| 裁剪 | 按人脸框扩展裁剪，再缩放到 64×64 |

清洗报告保存在 `data/processed_clean/clean_report.json`。

```bash
# 测试 200 张
python scripts/clean_data.py --limit 200

# 训练时使用清洗数据（config_wgan.yaml 已指向 processed_clean）
python src/train.py --config config_wgan.yaml
```

## 手动下载数据集（备用）

若 `download_data.py` 因网络失败，可：

1. 访问 [huggan/anime-faces](https://huggingface.co/datasets/huggan/anime-faces) 下载 `data.zip`
2. 解压图片到 `data/raw/`
3. 运行 `python scripts/preprocess.py`

## 常见问题

**CUDA OOM**：减小 `batch_size`（如 64 或 32）。

**Mode collapse（生成图像几乎相同）**：使用 `config_wgan.yaml` 训练。

**200 epoch 仍模糊**：属 64×64 DCGAN 上限；试 WGAN-GP + `best.pth`，或 128×128 + 更小 batch。

**Loss 不收敛**：确认 `data/processed/` 中有足够图片；以 sample 图为准，不以 loss 绝对值判断好坏。

**无 CUDA**：`config.yaml` 中 `device` 会自动 fallback 到 CPU（训练较慢）。
