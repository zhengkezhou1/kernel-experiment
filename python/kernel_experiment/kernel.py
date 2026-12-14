import dataclasses
import functools
import math
import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np

NUM_LANES = 128
LOG2E = math.log2(math.e)
DEFAULT_MASK_VALUE = -0.7 * float(np.finfo(np.dtype("float32")).max)
NT_DIM_NUMBERS = (((1,), (1,)), ((), ()))
NN_DIM_NUMBERS = (((1,), (0,)), ((), ()))


@dataclasses.dataclass(frozen=True)
class SplashConfig:
  bq: int = 512
  bkv: int = 512
  bkv_compute: int = 512
  seg_len: int = 400
  batch_segs: int = 8


def _compute_seg_kv_starts(
    q_segment_ids: jax.Array,
    kv_segment_ids: jax.Array,
    seg_len: int,
) -> jax.Array:
  """Computes the KV token start offset for each segment in Q."""
  q_len = q_segment_ids.shape[0]
  num_segs = (q_len + seg_len - 1) // seg_len
  sample_idx = jnp.arange(num_segs, dtype=jnp.int32) * seg_len
  seg_ids = q_segment_ids[sample_idx]
  int32_max = jnp.iinfo(jnp.int32).max
  kv_sorted = jnp.where(kv_segment_ids > 0, kv_segment_ids, int32_max)
  kv_starts = jnp.searchsorted(kv_sorted, seg_ids, side="left").astype(jnp.int32)
  max_start = kv_segment_ids.shape[0] - seg_len
  return jnp.minimum(kv_starts, max_start)


def _s400_macro_batch_kernel(
    # Prefetched scalars (SMEM)
    kv_starts_ref,
    # Inputs & Outputs (HBM)
    q_hbm_ref,
    k_hbm_ref,
    v_hbm_ref,
    o_hbm_ref,
    # Double-buffered macro-batch VMEM (each holds G * seg_len tokens)
    q_buf0,
    q_buf1,
    k_buf0,
    k_buf1,
    v_buf0,
    v_buf1,
    o_buf0,
    o_buf1,
    # Single-segment padded scratch (512, head_dim)
    q_pad_ref,
    k_pad_ref,
    v_pad_ref,
    # 3-stage pipeline intermediate ping-pong refs (distinct to avoid may-alias)
    qk0_ref,
    qk1_ref,
    p0_ref,
    p1_ref,
    linv0_ref,
    linv1_ref,
    # DMA semaphores (ping-pong)
    q_sem0,
    q_sem1,
    k_sem0,
    k_sem1,
    v_sem0,
    v_sem1,
    o_sem0,
    o_sem1,
    *,
    q_len: int,
    bq: int,
    bkv: int,
    head_dim: int,
    seg_len: int,
    batch_segs: int,
    mask_value: float,
):
  h = pl.program_id(0)
  head_dim_repeats = pl.cdiv(head_dim, NUM_LANES)
  bkv_repeats = bkv // NUM_LANES
  batch_tokens = batch_segs * seg_len
  col_mask = lax.broadcasted_iota(jnp.int32, (bq, bkv), 1) < seg_len

  # Zero-initialize padded scratch buffers once per head so [seg_len:512] stays 0.
  zeros_pad = jnp.zeros_like(q_pad_ref)
  q_pad_ref[...] = zeros_pad
  k_pad_ref[...] = zeros_pad
  v_pad_ref[...] = zeros_pad

  def load_batch(b, q_dst, k_dst, v_dst, qs, ks, vs):
    q_off = b * batch_tokens
    kv_off = pl.multiple_of(kv_starts_ref[b * batch_segs], 8)
    pltpu.make_async_copy(
        q_hbm_ref.at[h, pl.ds(q_off, batch_tokens), :], q_dst, qs
    ).start()
    pltpu.make_async_copy(
        k_hbm_ref.at[h, pl.ds(kv_off, batch_tokens), :], k_dst, ks
    ).start()
    pltpu.make_async_copy(
        v_hbm_ref.at[h, pl.ds(kv_off, batch_tokens), :], v_dst, vs
    ).start()

  def wait_load_batch(b, q_dst, k_dst, v_dst, qs, ks, vs):
    q_off = b * batch_tokens
    kv_off = pl.multiple_of(kv_starts_ref[b * batch_segs], 8)
    pltpu.make_async_copy(
        q_hbm_ref.at[h, pl.ds(q_off, batch_tokens), :], q_dst, qs
    ).wait()
    pltpu.make_async_copy(
        k_hbm_ref.at[h, pl.ds(kv_off, batch_tokens), :], k_dst, ks
    ).wait()
    pltpu.make_async_copy(
        v_hbm_ref.at[h, pl.ds(kv_off, batch_tokens), :], v_dst, vs
    ).wait()

  def store_batch(b, o_src, os):
    q_off = b * batch_tokens
    pltpu.make_async_copy(
        o_src, o_hbm_ref.at[h, pl.ds(q_off, batch_tokens), :], os
    ).start()

  def wait_store_batch(b, o_src, os):
    q_off = b * batch_tokens
    pltpu.make_async_copy(
        o_src, o_hbm_ref.at[h, pl.ds(q_off, batch_tokens), :], os
    ).wait()

  def stage_qk(local_s, q_buf, k_buf, qk_ref):
    q_pad_ref[pl.ds(0, seg_len), :] = q_buf[pl.ds(local_s * seg_len, seg_len), :]
    k_pad_ref[pl.ds(0, seg_len), :] = k_buf[pl.ds(local_s * seg_len, seg_len), :]
    q = (q_pad_ref[...].astype(jnp.float32) * LOG2E).astype(q_pad_ref.dtype)
    k = k_pad_ref[...]
    qk_ref[...] = lax.dot_general(
        q, k, NT_DIM_NUMBERS, preferred_element_type=jnp.float32
    )

  def stage_softmax(qk_ref, p_ref, linv_ref):
    qk = jnp.where(col_mask, qk_ref[...], mask_value)
    m = lax.broadcast_in_dim(qk.max(axis=-1), (bq, NUM_LANES), (0,))
    p = jnp.where(
        col_mask, jnp.exp2(qk - jnp.tile(m, (1, bkv_repeats))), 0.0
    )
    l = lax.broadcast_in_dim(p.sum(axis=-1), (bq, NUM_LANES), (0,))
    p_ref[...] = p
    linv_ref[...] = jnp.where(l == 0.0, 0.0, 1.0 / l)

  def stage_pv(local_s, p_ref, v_buf, linv_ref, o_buf):
    v_pad_ref[pl.ds(0, seg_len), :] = v_buf[pl.ds(local_s * seg_len, seg_len), :]
    p = p_ref[...]
    v = v_pad_ref[...]
    o = lax.dot_general(
        p, v, NN_DIM_NUMBERS, preferred_element_type=jnp.float32
    )
    l_inv = jnp.tile(linv_ref[...], (1, head_dim_repeats))[..., :head_dim]
    o_out = (o * l_inv).astype(o_buf.dtype)
    o_buf[pl.ds(local_s * seg_len, seg_len), :] = o_out[pl.ds(0, seg_len), :]

  def compute_macro_batch(q_buf, k_buf, v_buf, o_buf):
    """3-stage unrolled pipeline over G segments inside one macro-batch."""
    qks = (qk0_ref, qk1_ref)
    ps = (p0_ref, p1_ref)
    linvs = (linv0_ref, linv1_ref)

    # Prologue: s = 0, 1
    stage_qk(0, q_buf, k_buf, qks[0])
    stage_qk(1, q_buf, k_buf, qks[1])
    stage_softmax(qks[0], ps[0], linvs[0])

    # Steady-state (unrolled): QK(s), PV(s-2), Softmax(s-1)
    for s in range(2, batch_segs):
      cur = s & 1
      alt = cur ^ 1
      stage_qk(s, q_buf, k_buf, qks[cur])
      stage_pv(s - 2, ps[cur], v_buf, linvs[cur], o_buf)
      stage_softmax(qks[alt], ps[alt], linvs[alt])

    # Epilogue drain: last 2 segments
    c0 = batch_segs & 1
    c1 = c0 ^ 1
    stage_pv(batch_segs - 2, ps[c0], v_buf, linvs[c0], o_buf)
    stage_softmax(qks[c1], ps[c1], linvs[c1])
    stage_pv(batch_segs - 1, ps[c1], v_buf, linvs[c1], o_buf)

  num_full_segs = q_len // seg_len
  num_batches = num_full_segs // batch_segs
  assert num_batches >= 2 and num_batches % 2 == 0

  # --- Outer double-buffered macro-batch loop (e.g. 10 batches x 8 segs = 80 segs) ---
  load_batch(0, q_buf0, k_buf0, v_buf0, q_sem0, k_sem0, v_sem0)

  def batch_pair(pair_idx, _):
    b0 = pair_idx * 2
    b1 = b0 + 1

    # Even batch b0: prefetch b1 into buf1, compute b0 on buf0, store b0
    load_batch(b1, q_buf1, k_buf1, v_buf1, q_sem1, k_sem1, v_sem1)
    wait_load_batch(b0, q_buf0, k_buf0, v_buf0, q_sem0, k_sem0, v_sem0)
    @pl.when(b0 >= 2)
    def _():
      wait_store_batch(b0 - 2, o_buf0, o_sem0)
    compute_macro_batch(q_buf0, k_buf0, v_buf0, o_buf0)
    store_batch(b0, o_buf0, o_sem0)

    # Odd batch b1: prefetch b1+1 into buf0 (if any), compute b1 on buf1, store b1
    @pl.when(b1 + 1 < num_batches)
    def _():
      load_batch(b1 + 1, q_buf0, k_buf0, v_buf0, q_sem0, k_sem0, v_sem0)
    wait_load_batch(b1, q_buf1, k_buf1, v_buf1, q_sem1, k_sem1, v_sem1)
    @pl.when(b1 >= 3)
    def _():
      wait_store_batch(b1 - 2, o_buf1, o_sem1)
    compute_macro_batch(q_buf1, k_buf1, v_buf1, o_buf1)
    store_batch(b1, o_buf1, o_sem1)

  lax.fori_loop(0, num_batches // 2, batch_pair, None)
  wait_store_batch(num_batches - 2, o_buf0, o_sem0)
  wait_store_batch(num_batches - 1, o_buf1, o_sem1)

  # --- Final tail batch (remaining full segments + partial tail segment, e.g. seg 80 & 81) ---
  rem_full = num_full_segs - num_batches * batch_segs
  for r in range(rem_full):
    s_idx = num_batches * batch_segs + r
    q_off = s_idx * seg_len
    kv_off = pl.multiple_of(kv_starts_ref[s_idx], 8)
    pltpu.make_async_copy(
        q_hbm_ref.at[h, pl.ds(q_off, seg_len), :], q_pad_ref.at[pl.ds(0, seg_len), :], q_sem0
    ).start()
    pltpu.make_async_copy(
        k_hbm_ref.at[h, pl.ds(kv_off, seg_len), :], k_pad_ref.at[pl.ds(0, seg_len), :], k_sem0
    ).start()
    pltpu.make_async_copy(
        v_hbm_ref.at[h, pl.ds(kv_off, seg_len), :], v_pad_ref.at[pl.ds(0, seg_len), :], v_sem0
    ).start()
    pltpu.make_async_copy(
        q_hbm_ref.at[h, pl.ds(q_off, seg_len), :], q_pad_ref.at[pl.ds(0, seg_len), :], q_sem0
    ).wait()
    pltpu.make_async_copy(
        k_hbm_ref.at[h, pl.ds(kv_off, seg_len), :], k_pad_ref.at[pl.ds(0, seg_len), :], k_sem0
    ).wait()
    q_scaled = (q_pad_ref[...].astype(jnp.float32) * LOG2E).astype(q_pad_ref.dtype)
    qk0_ref[...] = lax.dot_general(
        q_scaled, k_pad_ref[...], NT_DIM_NUMBERS, preferred_element_type=jnp.float32
    )
    stage_softmax(qk0_ref, p0_ref, linv0_ref)
    pltpu.make_async_copy(
        v_hbm_ref.at[h, pl.ds(kv_off, seg_len), :], v_pad_ref.at[pl.ds(0, seg_len), :], v_sem0
    ).wait()
    o = lax.dot_general(
        p0_ref[...], v_pad_ref[...], NN_DIM_NUMBERS, preferred_element_type=jnp.float32
    )
    l_inv = jnp.tile(linv0_ref[...], (1, head_dim_repeats))[..., :head_dim]
    o_buf0[pl.ds(0, seg_len), :] = (o * l_inv).astype(o_buf0.dtype)[pl.ds(0, seg_len), :]
    pltpu.make_async_copy(
        o_buf0.at[pl.ds(0, seg_len), :], o_hbm_ref.at[h, pl.ds(q_off, seg_len), :], o_sem0
    ).start()
    pltpu.make_async_copy(
        o_buf0.at[pl.ds(0, seg_len), :], o_hbm_ref.at[h, pl.ds(q_off, seg_len), :], o_sem0
    ).wait()

  tail_len = q_len - num_full_segs * seg_len
  if tail_len > 0:
    s_tail = num_full_segs
    q_off = s_tail * seg_len
    kv_off = pl.multiple_of(kv_starts_ref[s_tail], 8)
    q_pad_ref[...] = zeros_pad
    pltpu.make_async_copy(
        q_hbm_ref.at[h, pl.ds(q_off, tail_len), :], q_pad_ref.at[pl.ds(0, tail_len), :], q_sem0
    ).start()
    pltpu.make_async_copy(
        k_hbm_ref.at[h, pl.ds(kv_off, seg_len), :], k_pad_ref.at[pl.ds(0, seg_len), :], k_sem0
    ).start()
    pltpu.make_async_copy(
        v_hbm_ref.at[h, pl.ds(kv_off, seg_len), :], v_pad_ref.at[pl.ds(0, seg_len), :], v_sem0
    ).start()
    pltpu.make_async_copy(
        q_hbm_ref.at[h, pl.ds(q_off, tail_len), :], q_pad_ref.at[pl.ds(0, tail_len), :], q_sem0
    ).wait()
    pltpu.make_async_copy(
        k_hbm_ref.at[h, pl.ds(kv_off, seg_len), :], k_pad_ref.at[pl.ds(0, seg_len), :], k_sem0
    ).wait()
    q_scaled = (q_pad_ref[...].astype(jnp.float32) * LOG2E).astype(q_pad_ref.dtype)
    qk0_ref[...] = lax.dot_general(
        q_scaled, k_pad_ref[...], NT_DIM_NUMBERS, preferred_element_type=jnp.float32
    )
    stage_softmax(qk0_ref, p0_ref, linv0_ref)
    pltpu.make_async_copy(
        v_hbm_ref.at[h, pl.ds(kv_off, seg_len), :], v_pad_ref.at[pl.ds(0, seg_len), :], v_sem0
    ).wait()
    o = lax.dot_general(
        p0_ref[...], v_pad_ref[...], NN_DIM_NUMBERS, preferred_element_type=jnp.float32
    )
    l_inv = jnp.tile(linv0_ref[...], (1, head_dim_repeats))[..., :head_dim]
    o_buf0[pl.ds(0, tail_len), :] = (o * l_inv).astype(o_buf0.dtype)[pl.ds(0, tail_len), :]
    pltpu.make_async_copy(
        o_buf0.at[pl.ds(0, tail_len), :], o_hbm_ref.at[h, pl.ds(q_off, tail_len), :], o_sem0
    ).start()
    pltpu.make_async_copy(
        o_buf0.at[pl.ds(0, tail_len), :], o_hbm_ref.at[h, pl.ds(q_off, tail_len), :], o_sem0
    ).wait()


def _pallas_kernel(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    q_segment_ids: jax.Array,
    kv_segment_ids: jax.Array,
    *,
    mask_value: float = DEFAULT_MASK_VALUE,
    config: SplashConfig = SplashConfig(),
) -> jax.Array:
  num_heads, q_len, head_dim = q.shape
  bq = config.bq
  bkv = config.bkv
  seg_len = config.seg_len
  batch_segs = config.batch_segs
  batch_tokens = batch_segs * seg_len

  kv_starts = _compute_seg_kv_starts(q_segment_ids, kv_segment_ids, seg_len)

  grid = (num_heads,)
  in_specs = [
      pl.BlockSpec(memory_space=pltpu.HBM),
      pl.BlockSpec(memory_space=pltpu.HBM),
      pl.BlockSpec(memory_space=pltpu.HBM),
  ]
  out_specs = pl.BlockSpec(memory_space=pltpu.HBM)
  scratch_shapes = [
      pltpu.VMEM((batch_tokens, head_dim), q.dtype),  # q_buf0
      pltpu.VMEM((batch_tokens, head_dim), q.dtype),  # q_buf1
      pltpu.VMEM((batch_tokens, head_dim), k.dtype),  # k_buf0
      pltpu.VMEM((batch_tokens, head_dim), k.dtype),  # k_buf1
      pltpu.VMEM((batch_tokens, head_dim), v.dtype),  # v_buf0
      pltpu.VMEM((batch_tokens, head_dim), v.dtype),  # v_buf1
      pltpu.VMEM((batch_tokens, head_dim), q.dtype),  # o_buf0
      pltpu.VMEM((batch_tokens, head_dim), q.dtype),  # o_buf1
      pltpu.VMEM((bq, head_dim), q.dtype),            # q_pad
      pltpu.VMEM((bkv, head_dim), k.dtype),           # k_pad
      pltpu.VMEM((bkv, head_dim), v.dtype),           # v_pad
      pltpu.VMEM((bq, bkv), jnp.float32),             # qk0
      pltpu.VMEM((bq, bkv), jnp.float32),             # qk1
      pltpu.VMEM((bq, bkv), jnp.float32),             # p0
      pltpu.VMEM((bq, bkv), jnp.float32),             # p1
      pltpu.VMEM((bq, NUM_LANES), jnp.float32),       # linv0
      pltpu.VMEM((bq, NUM_LANES), jnp.float32),       # linv1
      pltpu.SemaphoreType.DMA,                        # q_sem0
      pltpu.SemaphoreType.DMA,                        # q_sem1
      pltpu.SemaphoreType.DMA,                        # k_sem0
      pltpu.SemaphoreType.DMA,                        # k_sem1
      pltpu.SemaphoreType.DMA,                        # v_sem0
      pltpu.SemaphoreType.DMA,                        # v_sem1
      pltpu.SemaphoreType.DMA,                        # o_sem0
      pltpu.SemaphoreType.DMA,                        # o_sem1
  ]

  return pl.pallas_call(
      functools.partial(
          _s400_macro_batch_kernel,
          q_len=q_len,
          bq=bq,
          bkv=bkv,
          head_dim=head_dim,
          seg_len=seg_len,
          batch_segs=batch_segs,
          mask_value=mask_value,
      ),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=1,
          in_specs=in_specs,
          out_specs=out_specs,
          grid=grid,
          scratch_shapes=scratch_shapes,
      ),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel",),
      ),
      out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
      name="mha_256k_s400_macro8_fwd",
  )(kv_starts, q, k, v)
