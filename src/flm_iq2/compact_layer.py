"""P7.1: FastFlowLM's fused decode layer with compact weight blocks.

The layer streams every projection block (32 rows x 256 columns) through one
FIFO whose objects are q4nx's 5120 bytes. IQ2P needs 3460 bytes for IQ2_XXS
and 2820 for Q2_K, but 4880 for Q4_K, which only attn_v uses. apply() patches
iron's layer design in this process (the installed files are not modified):

- every q4nx-typed object is BLOCK bytes (q4nx.BLOCK_BYTES, the design's
  W_BLOCK and the proj kernel's weight argument);
- the k and v rows of the qkv projection take two objects per block
  (proj_accumulate2): a Q4_K block spills its last 32 columns into the second
  object. q rows (dq, a multiple of 512) keep one object per block: the core
  runs q and k|v as two row loops, and the runtime sequence moves k|v weights
  in stripes twice as long.

Anchors must match exactly once; a changed SDK source raises.
"""
import inspect
import textwrap

BLOCK = 3584
APPLIED = []


def _sub(text, old, new):
    if text.count(old) != 1:
        raise ValueError('layer design anchor changed: ' + old[:80])
    return text.replace(old, new)


def _redefine(module, source, name):
    scope = {}
    exec(compile(textwrap.dedent(source), '<p7 %s>' % name, 'exec'), module.__dict__, scope)
    return scope[name]


def apply():
    if APPLIED:
        return
    import aie.iron.kernels.flm_gemma4 as kernels
    import iron.operators.flm.q4nx as q4nx
    import iron.operators.flm.layer.design as design

    kernels.Q4NX_BLOCK_BYTES = BLOCK
    q4nx.BLOCK_BYTES = BLOCK
    design.W_BLOCK = BLOCK // 2

    # qkv: two objects per block
    weights = inspect.getsource(design.LayerDims.weights.fget)
    weights = _sub(weights, 'size = q4nx.packed_bytes(dout * din) // 2 if packed else dout * din',
                   'size = (q4nx.packed_bytes(dout * din) // 2 + (q4nx.packed_bytes((dout - dq) * din) // 2 if name == "qkv" else 0))'
                   ' if packed else dout * din')
    design.LayerDims.weights = _redefine(design, weights, 'weights')  # source keeps @property

    core = inspect.getsource(design._Array.proj_core)
    core = _sub(core, '        accumulate = self.k_proj_main\n',
                '        accumulate = self.k_proj_main\n'
                '        accumulate2 = self.k_proj_main.object_file.bind("proj_accumulate2", [\n'
                '            accumulate.arg_types()[0], accumulate.arg_types()[0], *accumulate.arg_types()[1:]])\n')
    core = _sub(core, 'def body(x_h, w_h, y_h, peer_h, acc, sums, swa, skip, zero, mac, store):',
                'def body(x_h, w_h, y_h, peer_h, acc, sums, swa, skip, zero, mac, store, mac2):')
    core = _sub(core, '            for M, K, packet in (\n', '            for index, (M, K, packet) in enumerate((\n')
    core = _sub(core, '                (arith.muli(dh, qkv_heads), g.model_dim, rope_packet),\n',
                '                (arith.muli(dh, _as_i32(g.num_attn_heads)), g.model_dim, rope_packet),\n'
                '                (arith.muli(dh, arith.subi(qkv_heads, _as_i32(g.num_attn_heads))), g.model_dim, rope_packet),\n')
    core = _sub(core, '            ):\n                for i in range_(', '            )):\n                for i in range_(')
    core = _sub(core, '''                        w, x = w_h.acquire(1), x_h.acquire(1)
                        mac(w, x, acc, sums, i, k)
                        w_h.release(1)
''', '''                        if index == 1:
                            ws, x = w_h.acquire(2), x_h.acquire(1)
                            mac2(ws[0], ws[1], x, acc, sums, i, k)
                            w_h.release(2)
                        else:
                            w, x = w_h.acquire(1), x_h.acquire(1)
                            mac(w, x, acc, sums, i, k)
                            w_h.release(1)
''')
    core = _sub(core, '                    store,\n                ],', '                    store,\n                    accumulate2,\n                ],')
    design._Array.proj_core = _redefine(design, core, 'proj_core')

    seq = inspect.getsource(design._sequence)
    seq = _sub(seq, '    def move_weights(w):\n', '    def move_weights(w, objects=1):\n')
    seq = _sub(seq, '        stripe = bpr * W_BLOCK\n', '        stripe = bpr * W_BLOCK * objects\n')
    seq = _sub(seq, '    move_weights(weights["qkv"])\n',
               '    _qkv = weights["qkv"]\n'
               '    _q = q4nx.packed_bytes(dims.dq * _qkv.din) // 2\n'
               '    move_weights(BlobWeight(_qkv.offset, _q, dims.dq, _qkv.din, True))\n'
               '    if not dims.skip:\n'
               '        move_weights(BlobWeight(_qkv.offset + _q, _qkv.size - _q, 2 * dims.dk, _qkv.din, True), 2)\n')
    design._sequence = _redefine(design, seq, '_sequence')
    APPLIED.append(BLOCK)
