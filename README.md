# 旅游照片艺术风格迁移（AdaIN + DINOv2）

把旅游照片转换成指定艺术风格的 PyTorch 项目。AdaIN 负责生成风格化结果，DINOv2 负责在测试时约束原图结构，并提供结构保持指标。

- 8 种程序生成的内置风格：油画、水彩、水墨、浮世绘、印象派、赛博霓虹、波普艺术、铅笔素描；也可上传自定义风格图
- Gradio 网页界面：「风格迁移」与「DINO 结构损失消融」两个标签页
- 命令行推理、decoder 微调训练脚本、冒烟测试

## 效果示例

| 原图 | 油画风格结果 |
| --- | --- |
| ![原图](assets/samples/travel_sample.png) | ![油画风格结果](assets/results/oil_result.png) |

原图与 8 张内置风格图都由 `style_presets.py` 程序生成，不含第三方美术作品；文件缺失时会在首次运行时自动重新生成。`assets/results/` 中是本项目运行得到的结果图。

## 环境要求

- Python 3.11（在 3.11.18 上验证）
- PyTorch 2.1.2 + torchvision 0.16.2（在 CUDA 12.1 环境验证；CPU 可运行，但 refinement 明显更慢）
- 首次运行需要联网下载 DINOv2 与 LPIPS 权重

## 安装

```bash
# 1) 创建环境
conda create -n style_transfer python=3.11 -y
conda activate style_transfer

# 2) 安装 PyTorch（CUDA 12.1）
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
# 仅 CPU 时改用：
# pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cpu

# 3) 安装其余依赖
pip install -r requirements.txt
```

## 权重准备

**必须手动下载**（`.gitignore` 已排除 `checkpoints/*.pth`，仓库不携带权重）：

1. 打开 AdaIN 发布页：<https://github.com/naoto0804/pytorch-AdaIN/releases/tag/v0.0.0>
2. 下载其中的 VGG 与 decoder 权重，保存为：
   - `checkpoints/vgg_normalised.pth`
   - `checkpoints/decoder.pth`

文件名必须与上面一致，`pipeline.py` 按这两个名字查找，缺失会直接抛出 `FileNotFoundError`。

**自动下载**（无需操作，首次运行时联网）：

- DINOv2 ViT-S/14 权重（约 88 MB），通过 `torch.hub` 从 `facebookresearch/dinov2` 拉取
- LPIPS 的 VGG16 权重（约 553 MB），首次计算指标时下载

两者都会缓存到项目内的 `.cache/torch`（`config.py` 中通过 `TORCH_HOME` 指定）。

## 运行

```bash
# 网页界面，默认地址 http://127.0.0.1:7860
python app.py

# 换端口 / 不加载 DINOv2（仅 AdaIN，启动更快）
python app.py --port 7861 --no-dino
```

命令行推理：

```bash
# 使用内置风格（--preset 可选值：oil watercolor ink ukiyo_e impressionist cyberpunk pop_art pencil）
python infer.py --content your_photo.jpg --preset ink --output outputs/ink.png

# 自定义风格图 + DINO 结构 refinement
python infer.py --content your_photo.jpg --style my_style.jpg --dino-weight 0.5 --refine-steps 60
```

微调 decoder（需要自备内容图与风格图目录）：

```bash
python train.py --content-dir path/to/content --style-dir path/to/style --steps 20000
```

训练产物为 `checkpoints/adain_dino.pth`。该文件存在时，推理会自动加载它并替换官方 decoder 权重。

测试：

```bash
python -m unittest discover -s tests -v
```

## 目录结构

```
app.py               Gradio 入口（风格迁移 + DINO 消融）
pipeline.py          风格迁移、DINO refinement、指标计算
adain.py             AdaIN 模型（VGG 编码器 + decoder）
dino_features.py     DINOv2 特征提取与结构损失
style_presets.py     8 种内置风格与示例照片的程序生成
config.py            路径、设备、缓存目录
infer.py             命令行推理
train.py             decoder 微调训练
tests/               冒烟测试
assets/              程序生成的风格图、示例照片与结果图
checkpoints/         AdaIN 权重（需自行下载，不提交）
outputs/             运行结果（不提交）
```

## 方法简述

- **生成**：AdaIN 把内容特征的均值与标准差对齐到风格特征，再由 decoder 还原成图像
- **结构约束（测试时）**：在 AdaIN 结果上用 Adam 直接优化像素，联合 content loss、style loss、DINOv2 结构损失与 TV 损失
- **指标**：LPIPS（内容距离）、VGG Gram 距离（风格距离）、DINO 图像/Patch 相似度与结构距离

## 已知局限

- 仓库内没有定量实验结果；界面中的消融标签页是单张图上的交互对比，不是数据集评测
- 默认使用官方 AdaIN 权重，仓库未包含训练好的 `adain_dino.pth`
- DINO refinement 是逐图优化，步数越多耗时越长
- 仅在 Windows + Python 3.11.18 + torch 2.1.2 + gradio 6.33.0 下验证过，其他版本未测试

## 第三方与许可

详见 `THIRD_PARTY_NOTICES.txt`。AdaIN 实现改编自 [naoto0804/pytorch-AdaIN](https://github.com/naoto0804/pytorch-AdaIN)（MIT），权重来自其发布页；DINOv2 通过 `torch.hub` 从 [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) 加载；LPIPS 用于指标计算。各项许可以对应官方仓库为准。
