"""P7: one decode layer's proj blob (FastFlowLM's layout) from the GGUF, lossless."""
import numpy as np

from flm_iq2 import compact as C
from flm_iq2 import pack

GLU_SLICE = 1024


def kinds(gguf, i):
    return {n: gguf.tensors['blk.%d.%s.weight' % (i, n)]['ggml_type'] for n in
            ('attn_q', 'attn_k', 'attn_v', 'attn_output', 'ffn_gate', 'ffn_up', 'ffn_down', 'inp_gate', 'proj')}


def grid(gguf, name):
    t = gguf.tensors[name]
    cols, rows = t['shape']
    return pack.tensor_blocks(t['ggml_type'], bytes(gguf.tensor(name)), rows, cols)


def interleave_up_gate(up, gate, glu_slice=GLU_SLICE):
    """Row-block grids of up and gate -> up_gate grid: per slice, glu_slice/2 up rows then gate rows."""
    half = glu_slice // 2 // 32
    nb = up.shape[0]
    if nb % half:
        raise ValueError('intermediate size must be a multiple of glu_slice / 2')
    parts = []
    for s in range(nb // half):
        parts += [up[s * half:(s + 1) * half], gate[s * half:(s + 1) * half]]
    return np.concatenate(parts, 0)


def pli_down_blocked(gguf, i, pli_d):
    """per_layer_model_proj rows of layer i (BF16 GGUF) in 32 x 256 bf16 blocks, element k*32 + m."""
    t = gguf.tensors['per_layer_model_proj.weight']
    cols, rows = t['shape']
    if t['ggml_type'] != 30:
        raise ValueError('per_layer_model_proj must be BF16')
    w = np.frombuffer(gguf.tensor('per_layer_model_proj.weight'), '<u2').reshape(rows, cols)[i * pli_d:(i + 1) * pli_d]
    b = w.reshape(pli_d // 32, 32, cols // 256, 256).transpose(0, 2, 3, 1)
    return np.ascontiguousarray(b).reshape(-1).view(np.uint8)


def layer_blob(gguf, i, dims, compact=True):
    """uint8 proj bytes for layer i, laid out as dims.weights (iron LayerDims).

    compact: the P7.1 layout (compact_layer.apply() must have patched dims);
    otherwise 5120-byte blocks.
    """
    W = dims.weights
    total = 2 * max(w.offset + w.size for w in W.values())
    out = np.zeros(total, np.uint8)
    q = grid(gguf, 'blk.%d.attn_q.weight' % i)
    parts = [q] if dims.skip else [q, grid(gguf, 'blk.%d.attn_k.weight' % i), grid(gguf, 'blk.%d.attn_v.weight' % i)]
    up_gate = interleave_up_gate(grid(gguf, 'blk.%d.ffn_up.weight' % i), grid(gguf, 'blk.%d.ffn_gate.weight' % i))
    if compact:
        c = lambda g: C.compact(g.reshape(-1, pack.BLOCK)).reshape(*g.shape[:2], C.BLOCK)
        qkv = C.layer_order(c(q))
        if not dims.skip:  # k and v: two objects per block
            kv = np.concatenate(parts[1:], 0)
            qkv = np.concatenate([qkv, C.layer_order2(C.compact2(kv.reshape(-1, pack.BLOCK)).reshape(*kv.shape[:2], 2, C.BLOCK))])
        blobs = {
            'qkv': qkv,
            'o': C.layer_order(c(grid(gguf, 'blk.%d.attn_output.weight' % i))),
            'up_gate': C.layer_order(c(up_gate)),
            'down': C.layer_order(c(grid(gguf, 'blk.%d.ffn_down.weight' % i))),
            'pli_down': pli_down_blocked(gguf, i, dims.geometry.pli_d),
            'pli_gate': C.bf16_blocked(c(grid(gguf, 'blk.%d.inp_gate.weight' % i))),
            'pli_up': C.bf16_blocked(c(grid(gguf, 'blk.%d.proj.weight' % i))),
        }
    else:
      blobs = {
        'qkv': pack.q4nx_order(np.concatenate(parts, 0)),
        'o': pack.q4nx_order(grid(gguf, 'blk.%d.attn_output.weight' % i)),
        'up_gate': pack.q4nx_order(up_gate),
        'down': pack.q4nx_order(grid(gguf, 'blk.%d.ffn_down.weight' % i)),
        'pli_down': pli_down_blocked(gguf, i, dims.geometry.pli_d),
        'pli_gate': pack.bf16_blocked_order(grid(gguf, 'blk.%d.inp_gate.weight' % i)),
        'pli_up': pack.bf16_blocked_order(grid(gguf, 'blk.%d.proj.weight' % i)),
    }
    for name, w in W.items():
        b = blobs[name]
        if b.size != 2 * w.size:
            raise ValueError('%s: %d bytes, layout wants %d' % (name, b.size, 2 * w.size))
        out[2 * w.offset:2 * w.offset + b.size] = b
    return out
