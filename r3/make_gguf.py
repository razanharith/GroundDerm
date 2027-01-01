"""Build an F16 GGUF of MMed-Llama-3-8B-EnIns from the original float32 weights.

    python r3/make_gguf.py models-R3/mmed-f16.gguf      (needs gguf and safetensors)

The 4-bit and 8-bit files are made from it with llama-quantize.

All metadata (tokenizer, chat template, hyperparameters) is copied from the
published Q3_K_M file, so files made from this one differ from it in weight
precision only. Llama Q/K matrices are permuted as in llama.cpp's converter.
"""
import glob, json, sys
from pathlib import Path
import numpy as np, torch
from gguf import GGMLQuantizationType as Q, GGUFReader, GGUFValueType as T, GGUFWriter
from safetensors import safe_open

SRC = glob.glob(str(Path.home() / ".cache/huggingface/hub/models--Henrychur--MMed-Llama-3-8B-EnIns/snapshots/*"))[0]
REF = Path.home() / ".lmstudio/models/tensorblock/MMed-Llama-3-8B-EnIns-GGUF/MMed-Llama-3-8B-EnIns-Q3_K_M.gguf"
OUT = sys.argv[1]
NH, NKV = 32, 8
HF = {"token_embd": "model.embed_tokens", "output_norm": "model.norm", "output": "lm_head",
      "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj",
      "attn_output": "self_attn.o_proj", "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj",
      "ffn_down": "mlp.down_proj", "attn_norm": "input_layernorm", "ffn_norm": "post_attention_layernorm"}


def permute(w, n):
    return w.reshape(n, 2, w.shape[0] // n // 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


def hf_name(g):
    p = g.split(".")
    return f"model.layers.{p[1]}.{HF[p[2]]}.weight" if p[0] == "blk" else f"{HF[p[0]]}.weight"


ref = GGUFReader(REF)
w = GGUFWriter(OUT, "llama")
for k, f in ref.fields.items():
    if k.startswith("GGUF.") or k in ("general.architecture", "general.file_type", "general.quantization_version"):
        continue
    if f.types[0] == T.ARRAY:
        w.add_array(k, f.contents())
    else:
        w.add_key_value(k, f.contents(), f.types[0])
w.add_file_type(1)
idx = json.load(open(f"{SRC}/model.safetensors.index.json"))["weight_map"]
names = [t.name for t in ref.tensors]
for t in ref.tensors:
    shape = tuple(int(x) for x in reversed(t.shape))
    dt = np.float32 if len(shape) == 1 else np.float16
    w.add_tensor_info(t.name, shape, np.dtype(dt), int(np.prod(shape)) * dt().nbytes)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_ti_data_to_file()
for n in names:
    h = hf_name(n)
    with safe_open(f"{SRC}/{idx[h]}", "pt") as s:
        x = s.get_tensor(h).to(torch.float32).numpy()
    if ".attn_q." in n: x = permute(x, NH)
    if ".attn_k." in n: x = permute(x, NKV)
    w.write_tensor_data(x if x.ndim == 1 else x.astype(np.float16))
w.close()
print("wrote", OUT, len(names))
