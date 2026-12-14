"""Turns the computer's two manga models into Core ML ones for the phone, so it reads pages the same way.

Run with the manga reader's own packages on the path, plus coremltools and torch 2.7:
  python convert_manga_models.py OUTPUT_FOLDER

It writes detector.mlpackage, encoder.mlpackage, decoder.mlpackage and vocab.txt. The detector is
comic-text-detector (GPL-3.0); the reader is manga-ocr (Apache-2.0).
"""
import math
import shutil
import sys
from pathlib import Path

import coremltools as ct
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)


def convert(name, module, example, inputs, outputs):
    with torch.no_grad():
        traced = torch.jit.trace(module, example, strict=False, check_trace=False)
    ct.convert(traced, inputs=inputs, outputs=[ct.TensorType(name=o) for o in outputs], convert_to="mlprogram",
               minimum_deployment_target=ct.target.iOS17, compute_precision=ct.precision.FLOAT16).save(out / f"{name}.mlpackage")


# ---- the detector: where the text is ----
def detector():
    from comic_text_detector.basemodel import TextDetBase
    model = TextDetBase(str(Path.home() / ".cache/manga-ocr/comictextdetector.pt"), device="cpu", act="leaky").eval()
    for m in model.modules():
        if type(m).__name__ == "Detect":
            m.inplace = False  # writing into slices does not convert
    example = torch.rand(1, 3, 1024, 1024)
    model(example)  # the box head builds its grid on the first run
    convert("detector", model, example, [ct.ImageType(name="image", shape=example.shape, scale=1 / 255)], ["boxes", "mask", "lines"])


# ---- the reader: what a line says ----
class Encoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixels):
        return self.model(pixel_values=pixels).last_hidden_state


class Decoder(nn.Module):
    """The text half, written out so it traces cleanly: four beams at once, answering for the last character only."""

    def __init__(self, bert_lm):
        super().__init__()
        self.bert = bert_lm.bert
        self.head = bert_lm.cls.predictions

    def attend(self, block, x, source, mask):
        heads = block.self.num_attention_heads
        width = block.self.attention_head_size
        split = lambda t: t.reshape(4, -1, heads, width).transpose(1, 2)  # fixed numbers: sizes read while tracing do not convert
        q, k, v = split(block.self.query(x)), split(block.self.key(source)), split(block.self.value(source))
        weights = q @ k.transpose(-1, -2) / math.sqrt(width)
        if mask is not None:
            weights = weights + mask
        got = (weights.softmax(-1) @ v).transpose(1, 2).reshape(4, -1, heads * width)
        return block.output.LayerNorm(block.output.dense(got) + x)

    def forward(self, ids, image):
        e = self.bert.embeddings
        place = torch.cumsum(torch.ones_like(ids[:1]), 1) - 1
        x = e.word_embeddings(ids) + e.position_embeddings(place) + e.token_type_embeddings(torch.zeros_like(ids))
        x = e.LayerNorm(x)
        later = (place[:, :, None] < place[:, None, :]).float()[:, None] * -10000.0
        image = image.expand(4, -1, -1)
        for layer in self.bert.encoder.layer:
            x = self.attend(layer.attention, x, x, later)
            x = self.attend(layer.crossattention, x, image, None)
            x = layer.output.LayerNorm(layer.output.dense(F.gelu(layer.intermediate.dense(x))) + x)
        last = x[:, -1]
        return self.head.decoder(self.head.transform.LayerNorm(F.gelu(self.head.transform.dense(last))))


def reader():
    from transformers import VisionEncoderDecoderModel
    from huggingface_hub import snapshot_download
    model = VisionEncoderDecoderModel.from_pretrained("kha-white/manga-ocr-base", attn_implementation="eager").eval()
    pixels = torch.rand(1, 3, 224, 224)
    ids = torch.tensor([[2, 10, 11]] * 4)
    with torch.no_grad():
        image = model.encoder(pixel_values=pixels).last_hidden_state
        decoder = Decoder(model.decoder).eval()
        real = model.decoder(input_ids=ids, encoder_hidden_states=image.expand(4, -1, -1)).logits[:, -1]
        assert torch.allclose(decoder(ids, image), real, atol=1e-3), "the written-out decoder disagrees with the model"
    convert("encoder", Encoder(model.encoder), pixels, [ct.TensorType(name="pixels", shape=pixels.shape)], ["image"])
    convert("decoder", decoder, (ids, image),
            [ct.TensorType(name="ids", shape=(4, ct.RangeDim(1, 300, default=3)), dtype=np.int32),
             ct.TensorType(name="image", shape=image.shape)], ["logits"])
    shutil.copy(Path(snapshot_download("kha-white/manga-ocr-base", local_files_only=True)) / "vocab.txt", out / "vocab.txt")


if "--reader" not in sys.argv:
    detector()
reader()
