from __future__ import annotations

import argparse

import gradio as gr
from PIL import Image

from config import DEVICE, SAMPLE_DIR, STYLE_DIR
from pipeline import StyleTransferPipeline
from style_presets import STYLE_LABELS, ensure_sample_content, ensure_style_presets


STYLE_PATHS = ensure_style_presets(STYLE_DIR)
SAMPLE_PATH = ensure_sample_content(SAMPLE_DIR)

METRIC_LABELS = {
    "lpips_content": "LPIPS 内容距离",
    "vgg_gram_style": "VGG Gram 风格距离",
    "dino_image_similarity": "DINO 图像相似度",
    "dino_patch_similarity": "DINO Patch 相似度",
    "dino_relation_distance": "DINO 结构距离",
    "runtime_seconds": "推理耗时（秒）",
}

CSS = """
:root {
  --canvas: #f5f7f8;
  --surface: #ffffff;
  --surface-soft: #e7f3f1;
  --text: #202a32;
  --muted: #546371;
  --line: #d8dfe5;
  --accent: #11685f;
  --accent-dark: #0c554e;
}
.gradio-container {
  max-width: 1440px !important;
  margin: 0 auto !important;
  background: var(--canvas) !important;
}
.app-shell { padding: 8px 4px 24px; }
.app-header {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 16px;
  padding: 24px 28px;
  margin-bottom: 20px;
}
.app-title {
  margin: 0 0 8px;
  color: var(--text);
  font-size: 28px;
  line-height: 1.25;
  font-weight: 700;
  letter-spacing: -0.02em;
}
.app-subtitle {
  margin: 0;
  color: var(--muted);
  font-size: 14px;
  line-height: 1.7;
}
.status-row { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 16px; }
.status-chip {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 5px 11px;
  border-radius: 999px;
  background: var(--surface-soft);
  color: var(--accent);
  font-size: 12px;
  font-weight: 650;
}
.panel, .result-panel {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 14px;
  padding: 18px;
  height: 100%;
}
.section-title {
  margin: 0 0 6px;
  color: var(--text);
  font-size: 16px;
  line-height: 1.4;
  font-weight: 700;
}
.section-kicker {
  margin: 0 0 14px;
  color: var(--muted);
  font-size: 12px;
  line-height: 1.6;
}
.helper-text { color: var(--muted); font-size: 12px; line-height: 1.65; }
.control-row { flex-wrap: wrap; gap: 16px !important; }
.control-row > div { min-width: 260px; flex: 1 1 260px; }
.style-preview, .result-image, .ablation-image {
  border: 1px solid var(--line) !important;
  border-radius: 12px !important;
  overflow: hidden !important;
  background: #f8fafb !important;
}
.metrics-table { border: 1px solid var(--line) !important; border-radius: 10px !important; overflow: hidden; }
.metrics-table table { font-variant-numeric: tabular-nums; }
.primary-action {
  background: var(--accent) !important;
  border-color: var(--accent) !important;
  color: #ffffff !important;
  font-weight: 700 !important;
  border-radius: 9px !important;
}
.primary-action:hover {
  background: var(--accent-dark) !important;
  border-color: var(--accent-dark) !important;
}
.tab-nav { border-bottom: 1px solid var(--line) !important; margin-bottom: 20px !important; gap: 6px !important; }
.tab-nav button {
  border-radius: 9px 9px 0 0 !important;
  color: var(--muted) !important;
  font-weight: 650 !important;
  padding: 10px 18px !important;
}
.tab-nav button.selected {
  color: var(--accent) !important;
  border-bottom: 2px solid var(--accent) !important;
  background: transparent !important;
}
.info-card {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 14px;
  padding: 18px 20px;
  margin-bottom: 18px;
}
.weight-row { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }
.weight-chip {
  padding: 6px 11px;
  border: 1px solid var(--line);
  border-radius: 8px;
  background: #f8fafb;
  color: var(--text);
  font-size: 12px;
  font-weight: 650;
}
@media (max-width: 900px) {
  .app-header { padding: 20px; }
  .app-title { font-size: 24px; }
  .panel, .result-panel { padding: 14px; }
}
"""


def create_theme():
    return gr.themes.Soft(
        primary_hue="teal",
        secondary_hue="slate",
        neutral_hue="slate",
        spacing_size="md",
        radius_size="lg",
        text_size="md",
    )


def metrics_to_rows(metrics):
    return [
        [METRIC_LABELS.get(key, key), f"{value:.6f}" if isinstance(value, float) else str(value)]
        for key, value in metrics.items()
    ]


def resolve_style(preset, uploaded_style):
    if uploaded_style is not None:
        return uploaded_style
    return Image.open(STYLE_PATHS[preset]).convert("RGB")


def style_options():
    return [(label, key) for key, label in STYLE_LABELS.items()]


def build_demo(pipeline: StyleTransferPipeline):
    dino_status = "已加载" if pipeline.dino else "未加载"
    with gr.Blocks(title="旅游照片艺术风格迁移") as demo:
        with gr.Column(elem_classes=["app-shell"]):
            gr.HTML(
                f"""
                <div class="app-header">
                  <h1 class="app-title">旅游照片艺术风格迁移</h1>
                  <p class="app-subtitle">
                    上传旅游照片，选择内置风格或自定义风格参考图。AdaIN 负责生成，DINOv2 负责结构约束与评价。
                  </p>
                  <div class="status-row">
                    <span class="status-chip">设备 · {DEVICE}</span>
                    <span class="status-chip">模型 · {pipeline.checkpoint_name}</span>
                    <span class="status-chip">DINOv2 · {dino_status}</span>
                  </div>
                </div>
                """
            )

            with gr.Tabs():
                with gr.Tab("风格迁移"):
                    with gr.Row(elem_classes=["control-row"]):
                        with gr.Column(elem_classes=["panel"]):
                            gr.Markdown("### 01　上传旅游照片", elem_classes=["section-title"])
                            gr.Markdown("建议使用地标、街景、山水或城市建筑照片。", elem_classes=["section-kicker"])
                            content_input = gr.Image(
                                type="pil",
                                label="旅游内容照片",
                                value=str(SAMPLE_PATH),
                                height=300,
                            )

                            gr.Markdown("### 02　选择艺术风格", elem_classes=["section-title"])
                            with gr.Row():
                                preset_input = gr.Dropdown(
                                    choices=style_options(),
                                    value="oil",
                                    label="内置风格",
                                    scale=2,
                                )
                                style_preview = gr.Image(
                                    type="pil",
                                    label="风格预览",
                                    value=str(STYLE_PATHS["oil"]),
                                    height=92,
                                    show_label=False,
                                    container=False,
                                    elem_classes=["style-preview"],
                                    scale=1,
                                )
                            style_upload = gr.Image(
                                type="pil",
                                label="上传风格参考图（优先使用）",
                                height=150,
                            )

                            with gr.Row():
                                alpha_input = gr.Slider(0.0, 1.0, value=1.0, step=0.05, label="风格强度")
                                size_input = gr.Dropdown(choices=[384, 512, 640], value=512, label="输出尺寸")
                            preserve_input = gr.Checkbox(value=False, label="保留原图颜色")
                            run_button = gr.Button("生成风格化照片", variant="primary", elem_classes=["primary-action"])

                        with gr.Column(elem_classes=["result-panel"]):
                            gr.Markdown("### 03　查看生成结果", elem_classes=["section-title"])
                            gr.Markdown("生成后可下载图片，并查看内容保持、风格距离和 DINO 结构指标。", elem_classes=["section-kicker"])
                            stylized_output = gr.Image(
                                type="pil",
                                label="风格化结果",
                                height=430,
                                elem_classes=["result-image"],
                            )
                            gr.Markdown("#### 自动指标", elem_classes=["section-title"])
                            metrics_output = gr.Dataframe(
                                headers=["指标", "数值"],
                                label="自动指标",
                                interactive=False,
                                elem_classes=["metrics-table"],
                            )
                            gr.Markdown(
                                "LPIPS 越低表示越接近原图；DINO Patch 相似度越高、结构距离越低表示结构保持越好；VGG Gram 距离越低表示越接近风格图。",
                                elem_classes=["helper-text"],
                            )

                    def run_transfer(content, preset, uploaded_style, alpha, size, preserve_color):
                        if content is None:
                            raise gr.Error("请先上传旅游内容照片")
                        style = resolve_style(preset, uploaded_style)
                        output, metrics = pipeline.stylize_with_metrics(
                            content,
                            style,
                            alpha=alpha,
                            preserve_color=preserve_color,
                            size=int(size),
                        )
                        return output, metrics_to_rows(metrics)

                    run_button.click(
                        run_transfer,
                        inputs=[content_input, preset_input, style_upload, alpha_input, size_input, preserve_input],
                        outputs=[stylized_output, metrics_output],
                    )
                    preset_input.change(
                        lambda preset: str(STYLE_PATHS[preset]),
                        inputs=[preset_input],
                        outputs=[style_preview],
                    )

                with gr.Tab("DINO 结构损失消融"):
                    gr.HTML(
                        """
                        <div class="info-card">
                          <div class="section-title">同一张 AdaIN 结果，比较不同 DINO 结构损失权重</div>
                          <div class="helper-text">
                            对基础结果进行测试时 refinement，观察地标、建筑边缘和区域关系的保持程度，以及风格强度之间的权衡。
                          </div>
                          <div class="weight-row">
                            <span class="weight-chip">0 · 不 refinement</span>
                            <span class="weight-chip">0.5 · 轻度结构约束</span>
                            <span class="weight-chip">2.0 · 较强结构约束</span>
                          </div>
                        </div>
                        """
                    )
                    with gr.Row(elem_classes=["control-row"]):
                        with gr.Column(elem_classes=["panel"]):
                            gr.Markdown("### 内容图", elem_classes=["section-title"])
                            ablation_content = gr.Image(
                                type="pil",
                                label="旅游内容照片",
                                value=str(SAMPLE_PATH),
                                height=280,
                            )

                        with gr.Column(elem_classes=["panel"]):
                            gr.Markdown("### 风格设置", elem_classes=["section-title"])
                            ablation_preset = gr.Dropdown(
                                choices=style_options(),
                                value="oil",
                                label="内置风格",
                            )
                            ablation_style_preview = gr.Image(
                                type="pil",
                                label="风格预览",
                                value=str(STYLE_PATHS["oil"]),
                                height=120,
                                show_label=False,
                                container=False,
                                elem_classes=["style-preview"],
                            )
                            ablation_style_upload = gr.Image(
                                type="pil",
                                label="上传风格参考图（可选）",
                                height=140,
                            )

                        with gr.Column(elem_classes=["panel"]):
                            gr.Markdown("### 消融设置", elem_classes=["section-title"])
                            gr.Markdown("步数越多，结构约束越充分，但等待时间也会增加。", elem_classes=["section-kicker"])
                            ablation_steps = gr.Slider(10, 100, value=30, step=10, label="refinement 步数")
                            gr.Markdown(
                                "建议先使用 10–30 步做快速比较；需要更稳定的结构保持时再增加到 50–100 步。",
                                elem_classes=["helper-text"],
                            )
                            ablation_button = gr.Button(
                                "运行 0 / 0.5 / 2.0 消融",
                                variant="primary",
                                elem_classes=["primary-action"],
                            )

                    gr.Markdown("### 消融结果", elem_classes=["section-title"])
                    gr.Markdown("三张图片按完整画面展开显示，可分别下载或全屏查看。", elem_classes=["section-kicker"])
                    with gr.Row(elem_classes=["control-row"]):
                        ablation_output_0 = gr.Image(
                            type="pil",
                            label="DINO=0（AdaIN baseline）",
                            height=430,
                            elem_classes=["ablation-image"],
                        )
                        ablation_output_05 = gr.Image(
                            type="pil",
                            label="DINO=0.5（轻度结构约束）",
                            height=430,
                            elem_classes=["ablation-image"],
                        )
                        ablation_output_2 = gr.Image(
                            type="pil",
                            label="DINO=2.0（较强结构约束）",
                            height=430,
                            elem_classes=["ablation-image"],
                        )
                    ablation_metrics = gr.Dataframe(
                        headers=["方法", "LPIPS 内容距离", "DINO Patch 相似度", "DINO 结构距离", "VGG Gram 风格距离"],
                        label="消融指标",
                        interactive=False,
                        elem_classes=["metrics-table"],
                    )
                    gr.Markdown(
                        "通常 DINO 权重越高，Patch 相似度越高、结构距离越低；但 VGG Gram 风格距离可能上升，说明风格被结构约束适度抑制。",
                        elem_classes=["helper-text"],
                    )

                    def run_ablation(content, preset, uploaded_style, steps):
                        if content is None:
                            raise gr.Error("请先上传旅游内容照片")
                        style = resolve_style(preset, uploaded_style)
                        base = pipeline.stylize(content, style, alpha=1.0, size=512)
                        rows = []
                        rendered = {}
                        for weight in (0.0, 0.5, 2.0):
                            if weight == 0.0:
                                output = base
                            else:
                                output, _ = pipeline.refine(
                                    content,
                                    style,
                                    base,
                                    dino_weight=weight,
                                    steps=int(steps),
                                    size=384,
                                )
                                output = output.resize(base.size, Image.Resampling.LANCZOS)
                            rendered[weight] = output
                            metrics = pipeline.compute_metrics(content, style, output)
                            rows.append(
                                [
                                    f"DINO={weight}",
                                    f"{metrics['lpips_content']:.4f}",
                                    f"{metrics.get('dino_patch_similarity', float('nan')):.4f}",
                                    f"{metrics.get('dino_relation_distance', float('nan')):.4f}",
                                    f"{metrics['vgg_gram_style']:.4f}",
                                ]
                            )
                        return rendered[0.0], rendered[0.5], rendered[2.0], rows

                    ablation_button.click(
                        run_ablation,
                        inputs=[ablation_content, ablation_preset, ablation_style_upload, ablation_steps],
                        outputs=[ablation_output_0, ablation_output_05, ablation_output_2, ablation_metrics],
                    )
                    ablation_preset.change(
                        lambda preset: str(STYLE_PATHS[preset]),
                        inputs=[ablation_preset],
                        outputs=[ablation_style_preview],
                    )

    return demo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--no-dino", action="store_true")
    args = parser.parse_args()

    pipeline = StyleTransferPipeline(device=DEVICE, load_dino=not args.no_dino)
    demo = build_demo(pipeline)
    demo.queue(max_size=8).launch(
        server_name=args.host,
        server_port=args.port,
        share=False,
        inbrowser=False,
        show_error=True,
        theme=create_theme(),
        css=CSS,
    )


if __name__ == "__main__":
    main()
