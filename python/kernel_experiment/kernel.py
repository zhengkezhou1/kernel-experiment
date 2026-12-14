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


def _s400_forward_kernel(
    # Prefetched scalars (SMEM)
    kv_starts_ref,
    # Inputs & Outputs (HBM)
    q_hbm_ref,
    k_hbm_ref,
    v_hbm_ref,
    o_hbm_ref,
    # Ping-pong VMEM buffers (distinct refs to avoid may-alias)
    q0_ref,
    q1_ref,
    k0_ref,
    k1_ref,
    v0_ref,
    v1_ref,
    o0_ref,
    o1_ref,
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
    mask_value: float,
):
  h = pl.program_id(0)
  head_dim_repeats = pl.cdiv(head_dim, NUM_LANES)
  bkv_repeats = bkv // NUM_LANES
  col_mask = lax.broadcasted_iota(jnp.int32, (bq, bkv), 1) < seg_len

  # Zero-initialize padded tail [seg_len:bkv] once per head.
  zeros_k = jnp.zeros_like(k0_ref)
  k0_ref[...] = zeros_k
  k1_ref[...] = zeros_k
  v0_ref[...] = zeros_k
  v1_ref[...] = zeros_k

  def load_q(s, dst, sem, size=seg_len):
    cp = pltpu.make_async_copy(
        q_hbm_ref.at[h, pl.ds(s * seg_len, size), :],
        dst.at[pl.ds(0, size), :],
        sem,
    )
    cp.start()
    return cp

  def load_k(s, dst, sem):
    kv_off = pl.multiple_of(kv_starts_ref[s], 8)
    cp = pltpu.make_async_copy(
        k_hbm_ref.at[h, pl.ds(kv_off, seg_len), :],
        dst.at[pl.ds(0, seg_len), :],
        sem,
    )
    cp.start()
    return cp

  def load_v(s, dst, sem):
    kv_off = pl.multiple_of(kv_starts_ref[s], 8)
    cp = pltpu.make_async_copy(
        v_hbm_ref.at[h, pl.ds(kv_off, seg_len), :],
        dst.at[pl.ds(0, seg_len), :],
        sem,
    )
    cp.start()
    return cp

  def store_o(s, src, sem, size=seg_len):
    cp = pltpu.make_async_copy(
        src.at[pl.ds(0, size), :],
        o_hbm_ref.at[h, pl.ds(s * seg_len, size), :],
        sem,
    )
    cp.start()
    return cp

  def wait_q(s, dst, sem, size=seg_len):
    pltpu.make_async_copy(
        q_hbm_ref.at[h, pl.ds(s * seg_len, size), :],
        dst.at[pl.ds(0, size), :],
        sem,
    ).wait()

  def wait_k(s, dst, sem):
    kv_off = pl.multiple_of(kv_starts_ref[s], 8)
    pltpu.make_async_copy(
        k_hbm_ref.at[h, pl.ds(kv_off, seg_len), :],
        dst.at[pl.ds(0, seg_len), :],
        sem,
    ).wait()

  def wait_v(s, dst, sem):
    kv_off = pl.multiple_of(kv_starts_ref[s], 8)
    pltpu.make_async_copy(
        v_hbm_ref.at[h, pl.ds(kv_off, seg_len), :],
        dst.at[pl.ds(0, seg_len), :],
        sem,
    ).wait()

  def wait_o(s, src, sem, size=seg_len):
    pltpu.make_async_copy(
        src.at[pl.ds(0, size), :],
        o_hbm_ref.at[h, pl.ds(s * seg_len, size), :],
        sem,
    ).wait()

  def stage_qk(q_ref, k_ref, qk_ref):
    q = (q_ref[...].astype(jnp.float32) * LOG2E).astype(q_ref.dtype)
    k = k_ref[...]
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

  def stage_pv(p_ref, v_ref, linv_ref, o_ref):
    p = p_ref[...]
    v = v_ref[...]
    o = lax.dot_general(
        p, v, NN_DIM_NUMBERS, preferred_element_type=jnp.float32
    )
    l_inv = jnp.tile(linv_ref[...], (1, head_dim_repeats))[..., :head_dim]
    o_ref[...] = (o * l_inv).astype(o_ref.dtype)

  num_full = q_len // seg_len
  n_even = (num_full // 2) * 2
  assert n_even >= 4, "Expected at least 4 full segments for 3-stage pipeline."

  # --- Prologue ---
  load_q(0, q0_ref, q_sem0)
  load_k(0, k0_ref, k_sem0)
  load_v(0, v0_ref, v_sem0)
  load_q(1, q1_ref, q_sem1)
  load_k(1, k1_ref, k_sem1)
  load_v(1, v1_ref, v_sem1)

  # Step 0: QK(0)
  wait_q(0, q0_ref, q_sem0)
  wait_k(0, k0_ref, k_sem0)
  stage_qk(q0_ref, k0_ref, qk0_ref)
  load_q(2, q0_ref, q_sem0)
  load_k(2, k0_ref, k_sem0)

  # Step 1: QK(1) + Softmax(0)
  wait_q(1, q1_ref, q_sem1)
  wait_k(1, k1_ref, k_sem1)
  stage_qk(q1_ref, k1_ref, qk1_ref)
  stage_softmax(qk0_ref, p0_ref, linv0_ref)
  load_q(3, q1_ref, q_sem1)
  load_k(3, k1_ref, k_sem1)

  # --- Steady-state 2x unrolled 3-stage loop (s = 2 .. n_even - 1) ---
  def steady_pair(pair_idx, _):
    s0 = 2 + pair_idx * 2
    s1 = s0 + 1

    # Even step s0: QK(s0), PV(s0 - 2), Softmax(s0 - 1)
    wait_q(s0, q0_ref, q_sem0)
    wait_k(s0, k0_ref, k_sem0)
    wait_v(s0 - 2, v0_ref, v_sem0)
    @pl.when(s0 >= 4)
    def _():
      wait_o(s0 - 4, o0_ref, o_sem0)

    stage_qk(q0_ref, k0_ref, qk0_ref)
    stage_pv(p0_ref, v0_ref, linv0_ref, o0_ref)
    stage_softmax(qk1_ref, p1_ref, linv1_ref)

    store_o(s0 - 2, o0_ref, o_sem0)
    load_v(s0, v0_ref, v_sem0)
    @pl.when(s0 + 2 < n_even)
    def _():
      load_q(s0 + 2, q0_ref, q_sem0)
      load_k(s0 + 2, k0_ref, k_sem0)

    # Odd step s1: QK(s1), PV(s1 - 2), Softmax(s1 - 1)
    wait_q(s1, q1_ref, q_sem1)
    wait_k(s1, k1_ref, k_sem1)
    wait_v(s1 - 2, v1_ref, v_sem1)
    @pl.when(s1 >= 5)
    def _():
      wait_o(s1 - 4, o1_ref, o_sem1)

    stage_qk(q1_ref, k1_ref, qk1_ref)
    stage_pv(p1_ref, v1_ref, linv1_ref, o1_ref)
    stage_softmax(qk0_ref, p0_ref, linv0_ref)

    store_o(s1 - 2, o1_ref, o_sem1)
    load_v(s1, v1_ref, v_sem1)
    @pl.when(s1 + 2 < n_even)
    def _():
      load_q(s1 + 2, q1_ref, q_sem1)
      load_k(s1 + 2, k1_ref, k_sem1)

  num_pairs = (n_even - 2) // 2
  lax.fori_loop(0, num_pairs, steady_pair, None)

  # --- Epilogue: drain last 2 segments (n_even - 2, n_even - 1) ---
  wait_v(n_even - 2, v0_ref, v_sem0)
  wait_o(n_even - 4, o0_ref, o_sem0)
  stage_pv(p0_ref, v0_ref, linv0_ref, o0_ref)
  stage_softmax(qk1_ref, p1_ref, linv1_ref)
  store_o(n_even - 2, o0_ref, o_sem0)

  wait_v(n_even - 1, v1_ref, v_sem1)
  wait_o(n_even - 3, o1_ref, o_sem1)
  stage_pv(p1_ref, v1_ref, linv1_ref, o1_ref)
  store_o(n_even - 1, o1_ref, o_sem1)

  wait_o(n_even - 2, o0_ref, o_sem0)
  wait_o(n_even - 1, o1_ref, o_sem1)

  # --- Remainder full segment (if num_full is odd, e.g. seg 80) ---
  if num_full > n_even:
    s_rem = n_even
    load_q(s_rem, q0_ref, q_sem0)
    load_k(s_rem, k0_ref, k_sem0)
    load_v(s_rem, v0_ref, v_sem0)
    wait_q(s_rem, q0_ref, q_sem0)
    wait_k(s_rem, k0_ref, k_sem0)
    stage_qk(q0_ref, k0_ref, qk0_ref)
    stage_softmax(qk0_ref, p0_ref, linv0_ref)
    wait_v(s_rem, v0_ref, v_sem0)
    stage_pv(p0_ref, v0_ref, linv0_ref, o0_ref)
    store_o(s_rem, o0_ref, o_sem0)
    wait_o(s_rem, o0_ref, o_sem0)

  # --- Tail partial segment (e.g. 32768 - 81*400 = 368 tokens) ---
  tail_len = q_len - num_full * seg_len
  if tail_len > 0:
    s_tail = num_full
    load_q(s_tail, q0_ref, q_sem0, size=tail_len)
    load_k(s_tail, k0_ref, k_sem0)
    load_v(s_tail, v0_ref, v_sem0)
    wait_q(s_tail, q0_ref, q_sem0, size=tail_len)
    wait_k(s_tail, k0_ref, k_sem0)
    stage_qk(q0_ref, k0_ref, qk0_ref)
    stage_softmax(qk0_ref, p0_ref, linv0_ref)
    wait_v(s_tail, v0_ref, v_sem0)
    stage_pv(p0_ref, v0_ref, linv0_ref, o0_ref)
    store_o(s_tail, o0_ref, o_sem0, size=tail_len)
    wait_o(s_tail, o0_ref, o_sem0, size=tail_len)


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

  kv_starts = _compute_seg_kv_starts(q_segment_ids, kv_segment_ids, seg_len)

  grid = (num_heads,)
  in_specs = [
      pl.BlockSpec(memory_space=pltpu.HBM),
      pl.BlockSpec(memory_space=pltpu.HBM),
      pl.BlockSpec(memory_space=pltpu.HBM),
  ]
  out_specs = pl.BlockSpec(memory_space=pltpu.HBM)
  scratch_shapes = [
      pltpu.VMEM((bq, head_dim), q.dtype),          # q0
      pltpu.VMEM((bq, head_dim), q.dtype),          # q1
      pltpu.VMEM((bkv, head_dim), k.dtype),         # k0
      pltpu.VMEM((bkv, head_dim), k.dtype),         # k1
      pltpu.VMEM((bkv, head_dim), v.dtype),         # v0
      pltpu.VMEM((bkv, head_dim), v.dtype),         # v1
      pltpu.VMEM((bq, head_dim), q.dtype),          # o0
      pltpu.VMEM((bq, head_dim), q.dtype),          # o1
      pltpu.VMEM((bq, bkv), jnp.float32),           # qk0
      pltpu.VMEM((bq, bkv), jnp.float32),           # qk1
      pltpu.VMEM((bq, bkv), jnp.float32),           # p0
      pltpu.VMEM((bq, bkv), jnp.float32),           # p1
      pltpu.VMEM((bq, NUM_LANES), jnp.float32),     # linv0
      pltpu.VMEM((bq, NUM_LANES), jnp.float32),     # linv1
      pltpu.SemaphoreType.DMA,                      # q_sem0
      pltpu.SemaphoreType.DMA,                      # q_sem1
      pltpu.SemaphoreType.DMA,                      # k_sem0
      pltpu.SemaphoreType.DMA,                      # k_sem1
      pltpu.SemaphoreType.DMA,                      # v_sem0
      pltpu.SemaphoreType.DMA,                      # v_sem1
      pltpu.SemaphoreType.DMA,                      # o_sem0
      pltpu.SemaphoreType.DMA,                      # o_sem1
  ]

  return pl.pallas_call(
      functools.partial(
          _s400_forward_kernel,
          q_len=q_len,
          bq=bq,
          bkv=bkv,
          head_dim=head_dim,
          seg_len=seg_len,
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
      name="mha_256k_s400_std_softmax_fwd",
  )(kv_starts, q, k, v)
