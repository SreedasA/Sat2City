"""Run an exported ONNX model wherever a PyTorch height model is expected."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch import nn


def cuda_available() -> bool:
    return "CUDAExecutionProvider" in ort.get_available_providers()


class OnnxHeight(nn.Module):
    """(B,3,H,W) normalised image -> (B,H,W) height in metres, like DAv2Height.

    The exports have a fixed input size (`input_size`, square), so the
    caller has to feed that size; `sat2city.infer.predict_large` does.
    """

    def __init__(self, path: str | Path, device: str = "cpu"):
        super().__init__()
        providers = ["CPUExecutionProvider"]
        if device == "cuda":
            if not cuda_available():
                raise RuntimeError("this onnxruntime build has no CUDA support")
            providers = ["CUDAExecutionProvider"] + providers
        self.session = ort.InferenceSession(str(path), providers=providers)
        # ONNX Runtime falls back to the CPU with only a log line when CUDA fails to load.
        if device == "cuda" and self.session.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError("CUDA provider failed to load")
        inp = self.session.get_inputs()[0]
        self.input_name, self.input_size = inp.name, inp.shape[2]
        self.dtype = np.float16 if "float16" in inp.type else np.float32

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        x = pixel_values.detach().float().cpu().numpy().astype(self.dtype)
        y = self.session.run(None, {self.input_name: x})[0]
        return torch.from_numpy(y.astype(np.float32)).to(pixel_values.device)
