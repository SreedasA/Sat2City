"""Export a training run to ONNX: FP32, FP16 and INT8 (dynamic, MatMul weights only).

The input size is fixed, by default the size the run's test tiles are evaluated at.
Usage: python scripts/export_onnx.py RUN_NAME [--size 1022]
Writes <run>/onnx/<size>_{fp32,fp16,int8}.onnx.
"""

import argparse

import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AttentionInterface

from sat2city.infer import load_run

TEST_SIZE = {"dfc19": 1022, "dfc23": 518}


def fused_attention(module, query, key, value, attention_mask, scaling=None, **kwargs):
    """Export each attention layer as ONNX Runtime's own operator.

    The default export spells attention out and adds an always-true mask and a NaN check, which is
    slow on the 5,330 x 5,330 attention maps of a 1022 px tile.
    """
    batch, heads, tokens, dim = query.shape
    q, k, v = (t.transpose(1, 2).reshape(batch, tokens, heads * dim) for t in (query, key, value))
    out = torch.onnx.ops.symbolic("com.microsoft::MultiHeadAttention", (q, k, v), {"num_heads": heads},
                                  dtype=q.dtype, shape=q.shape, version=1)
    return out.reshape(batch, tokens, heads, dim), None


def export(model, size, path, dtype):
    x = torch.randn(1, 3, size, size, dtype=dtype)
    torch.onnx.export(model.to(dtype), (x,), str(path), input_names=["pixel_values"], output_names=["height"],
                      opset_version=18, dynamo=True, external_data=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--size", type=int, help="input height and width, a multiple of 14")
    args = ap.parse_args()

    run = load_run(args.run, device="cpu")  # exporting only traces the model, no GPU needed
    size = args.size or TEST_SIZE[run.cfg["dataset"]]
    if size % 14:
        raise SystemExit("--size must be a multiple of 14 (the DAv2 patch size)")
    if hasattr(run.model, "net"):
        AttentionInterface.register("onnx_fused", fused_attention)
        run.model.net.set_attn_implementation("onnx_fused")
    out = run.dir / "onnx"
    out.mkdir(exist_ok=True)
    fp32, fp16, int8 = (out / f"{size}_{kind}.onnx" for kind in ("fp32", "fp16", "int8"))

    export(run.model, size, fp32, torch.float32)
    export(run.model, size, fp16, torch.float16)
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul"])
    for path in (fp32, fp16, int8):
        print(f"{path}  {path.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
