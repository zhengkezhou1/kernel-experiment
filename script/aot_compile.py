import jax
from jax.experimental import topologies
from jax.experimental.layout import Format, Layout
import jax.numpy as jnp
from jax.sharding import SingleDeviceSharding
import numpy as np
from kernel_experiment.splash_attention import (
    DEFAULT_MASK_VALUE,
    SegmentIds,
    SplashConfig,
)
from kernel_experiment.splash_attention import splash_attention_kernel as sk
from kernel_experiment.splash_attention import splash_attention_mask_info as mask_info_lib

topo = topologies.get_topology_desc(topology_name="tpu7x=2x2x1", platform="tpu")
sh = SingleDeviceSharding(topo.devices[0])
fmt = Format(Layout.AUTO, sh)

num_heads = 8
q_len = 32768
kv_len = 1048576
head_dim = 72
bq = 512
bkv = 512
bkv_compute = 512
seg_len = 400
dtype = jnp.bfloat16

# Precompute exact S=400 sparse block table on CPU (186 active blocks, ~2.2 KiB SMEM)
kv_seg_np = (np.arange(kv_len, dtype=np.int32) // seg_len) + 1
q_seg_np = kv_seg_np[q_len : 2 * q_len]  # rank 1 (typical unaligned start)
qb = q_seg_np.reshape(q_len // bq, bq)
kvb = kv_seg_np.reshape(kv_len // bkv, bkv)
overlap = (kvb.max(axis=1)[None, :] >= qb.min(axis=1)[:, None]) & (
    kvb.min(axis=1)[None, :] <= qb.max(axis=1)[:, None]
)
rows, cols = np.nonzero(overlap)
fwd_mask_info = mask_info_lib.MaskInfo(
    mask_next=None,
    active_rows=rows.astype(np.int32),
    active_cols=cols.astype(np.int32),
    num_active_blocks=np.array([len(rows)], dtype=np.int32),
    block_mask=np.ones(len(rows), dtype=np.int8),  # partial mask -> segment_ids
    partial_mask_blocks=None,
    q_sequence=None,
)

config = SplashConfig(
    block_q=bq,
    block_kv=bkv,
    block_kv_compute=bkv_compute,
    use_experimental_scheduler=True,
)
attn = sk.SplashAttentionKernel(
    fwd_mask_info=fwd_mask_info,
    dkv_mask_info=None,
    mask_value=DEFAULT_MASK_VALUE,
    is_mqa=False,
    config=config,
    mask_function=None,
    fwd_mask_sparsity=float(len(rows)) / ((q_len // bq) * (kv_len // bkv)),
    dkv_mask_sparsity=0.0,
    save_residuals=False,
)

q = jax.ShapeDtypeStruct((num_heads, q_len, head_dim), dtype=dtype, sharding=sh)
k = jax.ShapeDtypeStruct((num_heads, kv_len, head_dim), dtype=dtype, sharding=sh)
v = jax.ShapeDtypeStruct((num_heads, kv_len, head_dim), dtype=dtype, sharding=sh)
q_seg = jax.ShapeDtypeStruct((q_len,), dtype=jnp.int32, sharding=sh)
kv_seg = jax.ShapeDtypeStruct((kv_len,), dtype=jnp.int32, sharding=sh)


def fn(q, k, v, q_seg, kv_seg):
  return attn(q, k, v, segment_ids=SegmentIds(q=q_seg, kv=kv_seg))


jax.jit(fn, in_shardings=fmt, out_shardings=fmt).lower(
    q, k, v, q_seg, kv_seg
).compile()
