import unittest

import torch
from PIL import Image

from adain import AdaINModel, adaptive_instance_normalization, calc_mean_std, gram_matrix
from config import CHECKPOINT_DIR, SAMPLE_DIR, STYLE_DIR
from pipeline import StyleTransferPipeline
from style_presets import ensure_sample_content, ensure_style_presets


class AdaINSmokeTest(unittest.TestCase):
    def test_mean_std_and_adain(self):
        content = torch.randn(2, 8, 16, 16)
        style = torch.randn(2, 8, 12, 12)
        output = adaptive_instance_normalization(content, style)
        self.assertEqual(output.shape, content.shape)
        mean, std = calc_mean_std(output)
        style_mean, style_std = calc_mean_std(style)
        self.assertTrue(torch.allclose(mean, style_mean, atol=1e-4))
        self.assertTrue(torch.allclose(std, style_std, atol=1e-4))

    def test_gram_matrix(self):
        features = torch.randn(2, 4, 8, 8)
        gram = gram_matrix(features)
        self.assertEqual(gram.shape, (2, 4, 4))

    def test_pretrained_model_forward(self):
        model = AdaINModel(
            CHECKPOINT_DIR / "vgg_normalised.pth",
            CHECKPOINT_DIR / "decoder.pth",
        )
        model.eval()
        content = torch.rand(1, 3, 64, 64)
        style = torch.rand(1, 3, 48, 48)
        with torch.no_grad():
            output = model(content, style)
        self.assertEqual(output.shape, content.shape)
        self.assertTrue(torch.isfinite(output).all())

    def test_pipeline_without_dino(self):
        ensure_style_presets(STYLE_DIR)
        sample = ensure_sample_content(SAMPLE_DIR)
        pipeline = StyleTransferPipeline(load_dino=False)
        with Image.open(sample) as content, Image.open(STYLE_DIR / "oil.png") as style:
            output = pipeline.stylize(content, style, size=128)
        self.assertEqual(output.mode, "RGB")
        self.assertGreater(output.width, 0)
        self.assertGreater(output.height, 0)


if __name__ == "__main__":
    unittest.main()
