import torch
from torch import nn
from torch.nn import functional as F


def calc_mean_std(feat, eps=1e-5):
    batch_size, channels = feat.shape[:2]
    flat = feat.reshape(batch_size, channels, -1)
    mean = flat.mean(dim=2).reshape(batch_size, channels, 1, 1)
    var = flat.var(dim=2, unbiased=False).reshape(batch_size, channels, 1, 1)
    return mean, (var + eps).sqrt()


def adaptive_instance_normalization(content_feat, style_feat):
    style_mean, style_std = calc_mean_std(style_feat)
    content_mean, content_std = calc_mean_std(content_feat)
    normalized = (content_feat - content_mean) / content_std
    return normalized * style_std + style_mean


def gram_matrix(feat):
    batch_size, channels, height, width = feat.shape
    flat = feat.reshape(batch_size, channels, height * width)
    return torch.bmm(flat, flat.transpose(1, 2)) / (height * width)


def total_variation(image):
    vertical = (image[:, :, 1:, :] - image[:, :, :-1, :]).abs().mean()
    horizontal = (image[:, :, :, 1:] - image[:, :, :, :-1]).abs().mean()
    return vertical + horizontal


def build_vgg():
    return nn.Sequential(
        nn.Conv2d(3, 3, (1, 1)),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(3, 64, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(64, 64, (3, 3)),
        nn.ReLU(),
        nn.MaxPool2d((2, 2), (2, 2), (0, 0), ceil_mode=True),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(64, 128, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(128, 128, (3, 3)),
        nn.ReLU(),
        nn.MaxPool2d((2, 2), (2, 2), (0, 0), ceil_mode=True),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(128, 256, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(256, 256, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(256, 256, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(256, 256, (3, 3)),
        nn.ReLU(),
        nn.MaxPool2d((2, 2), (2, 2), (0, 0), ceil_mode=True),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(256, 512, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(512, 512, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(512, 512, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(512, 512, (3, 3)),
        nn.ReLU(),
        nn.MaxPool2d((2, 2), (2, 2), (0, 0), ceil_mode=True),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(512, 512, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(512, 512, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(512, 512, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(512, 512, (3, 3)),
        nn.ReLU(),
    )


def build_decoder():
    return nn.Sequential(
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(512, 256, (3, 3)),
        nn.ReLU(),
        nn.Upsample(scale_factor=2, mode="nearest"),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(256, 256, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(256, 256, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(256, 256, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(256, 128, (3, 3)),
        nn.ReLU(),
        nn.Upsample(scale_factor=2, mode="nearest"),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(128, 128, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(128, 64, (3, 3)),
        nn.ReLU(),
        nn.Upsample(scale_factor=2, mode="nearest"),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(64, 64, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(64, 3, (3, 3)),
    )


class VGGEncoder(nn.Module):
    def __init__(self, vgg):
        super().__init__()
        layers = list(vgg.children())
        self.enc_1 = nn.Sequential(*layers[:4])
        self.enc_2 = nn.Sequential(*layers[4:11])
        self.enc_3 = nn.Sequential(*layers[11:18])
        self.enc_4 = nn.Sequential(*layers[18:31])
        for parameter in self.parameters():
            parameter.requires_grad_(False)

    def encode_with_intermediate(self, image):
        feat_1 = self.enc_1(image)
        feat_2 = self.enc_2(feat_1)
        feat_3 = self.enc_3(feat_2)
        feat_4 = self.enc_4(feat_3)
        return [feat_1, feat_2, feat_3, feat_4]

    def encode(self, image):
        return self.enc_4(self.enc_3(self.enc_2(self.enc_1(image))))


class AdaINModel(nn.Module):
    def __init__(self, vgg_path, decoder_path):
        super().__init__()
        vgg = build_vgg()
        state = torch.load(vgg_path, map_location="cpu")
        vgg.load_state_dict(state)
        self.encoder = VGGEncoder(vgg)
        self.decoder = build_decoder()
        decoder_state = torch.load(decoder_path, map_location="cpu")
        self.decoder.load_state_dict(decoder_state)
        self.encoder.eval()
        self.decoder.eval()

    def load_decoder(self, decoder_path):
        state = torch.load(decoder_path, map_location="cpu")
        if "decoder" in state:
            state = state["decoder"]
        self.decoder.load_state_dict(state)

    def forward(self, content, style, alpha=1.0):
        content_feat = self.encoder.encode(content)
        style_feat = self.encoder.encode(style)
        fused = adaptive_instance_normalization(content_feat, style_feat)
        fused = alpha * fused + (1.0 - alpha) * content_feat
        return self.decoder(fused)

    def forward_with_features(self, content, style, alpha=1.0):
        content_feat = self.encoder.encode(content)
        style_feats = self.encoder.encode_with_intermediate(style)
        fused = adaptive_instance_normalization(content_feat, style_feats[-1])
        fused = alpha * fused + (1.0 - alpha) * content_feat
        generated = self.decoder(fused)
        generated_feats = self.encoder.encode_with_intermediate(generated)
        return generated, generated_feats, style_feats, fused

    def content_loss(self, generated_feats, target_feat):
        return F.mse_loss(generated_feats[-1], target_feat)

    def style_loss(self, generated_feats, style_feats):
        loss = generated_feats[0].new_zeros(())
        for generated_feat, style_feat in zip(generated_feats, style_feats):
            generated_mean, generated_std = calc_mean_std(generated_feat)
            style_mean, style_std = calc_mean_std(style_feat)
            loss = loss + F.mse_loss(generated_mean, style_mean)
            loss = loss + F.mse_loss(generated_std, style_std)
        return loss

    def gram_style_loss(self, generated_feats, style_feats):
        loss = generated_feats[0].new_zeros(())
        for generated_feat, style_feat in zip(generated_feats, style_feats):
            loss = loss + F.mse_loss(gram_matrix(generated_feat), gram_matrix(style_feat))
        return loss
