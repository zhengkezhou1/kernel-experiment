import functools
import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np

NUM_LANES = 128
LOG2E = 1.4426950408889634
DEFAULT_MASK_VALUE = -0.7 * float(np.finfo(np.dtype("float32")).max)
NT_DIM_NUMBERS = (((1,), (1,)), ((), ()))
NN_DIM_NUMBERS = (((1,), (0,)), ((), ()))


def _forward_kernel(
    # Inputs (VMEM)
    q_ref,
    k_ref,
    v_ref,
    # Outputs (VMEM)
    o_ref,
    # Scratch accumulators (VMEM)
    m_scratch_ref,
    l_scratch_ref,
    o_scratch_ref,
    # Separate ping-pong QK VMEM buffers (distinct allocations -> static no-alias)
    qk0_ref,
    qk1_ref,
    *,
    seq_len: int,
    bq: int,
    bkv_compute: int,
    head_dim: int,
):
  head_dim_repeats = pl.cdiv(head_dim, NUM_LANES)
  bkv_repeats = bkv_compute // NUM_LANES
  num_iters = seq_len // bkv_compute
  assert num_iters >= 2 and num_iters % 2 == 0, (
      f"Unrolled 2-stage pipeline requires even num_iters >= 2, got {num_iters}"
  )

  o_scratch_ref[...] = jnp.zeros_like(o_scratch_ref)
  m_scratch_ref[...] = jnp.full_like(m_scratch_ref, DEFAULT_MASK_VALUE)
  l_scratch_ref[...] = jnp.zeros_like(l_scratch_ref)
  q_scaled = (q_ref[...].astype(jnp.float32) * LOG2E).astype(q_ref.dtype)

  def compute_qk(idx, dst_qk_ref):
    slice_k = pl.ds(idx * bkv_compute, bkv_compute)
    k = k_ref[slice_k, :]
    dst_qk_ref[...] = lax.dot_general(
        q_scaled, k, NT_DIM_NUMBERS, preferred_element_type=jnp.float32
    )

  def softmax_and_pv(idx, src_qk_ref):
    qk = src_qk_ref[...]
    m_prev = m_scratch_ref[...]
    l_prev = l_scratch_ref[...]

    m_curr = qk.max(axis=-1)[:, None]
    m_next = jnp.maximum(m_prev, m_curr)

    s_curr = jnp.exp2(qk - jnp.tile(m_next, (1, bkv_repeats)))
    l_curr = lax.broadcast_in_dim(s_curr.sum(axis=-1), l_prev.shape, (0,))

    alpha = jnp.exp2(m_prev - m_next)
    l_next = l_curr + alpha * l_prev
    m_scratch_ref[...] = m_next
    l_scratch_ref[...] = l_next

    slice_v = pl.ds(idx * bkv_compute, bkv_compute)
    v = v_ref[slice_v, :].astype(jnp.float32)
    o_curr = lax.dot_general(
        s_curr, v, NN_DIM_NUMBERS, preferred_element_type=jnp.float32
    )
    alpha_o = jnp.tile(alpha, (1, head_dim_repeats))[..., :head_dim]
    o_scratch_ref[...] = alpha_o * o_scratch_ref[...] + o_curr

  # Prologue: QK_0 -> qk0
  compute_qk(0, qk0_ref)

  # Fully unrolled 2-stage pipeline (only QK staged in VMEM; S and alpha stay fused in VREG):
  #   Even step i:   QK_{i+1} -> qk1,  Softmax_i + PV_i     <- qk0
  #   Odd  step i+1: QK_{i+2} -> qk0,  Softmax_{i+1}+PV_{i+1} <- qk1
  def body(k, _):
    i = 2 * k
    compute_qk(i + 1, qk1_ref)
    softmax_and_pv(i, qk0_ref)

    compute_qk(i + 2, qk0_ref)
    softmax_and_pv(i + 1, qk1_ref)

  lax.fori_loop(0, (num_iters - 2) // 2, body, None, unroll=True)

  # Epilogue: overlap QK_{N-1} with Softmax_{N-2}+PV_{N-2}, then drain Softmax_{N-1}+PV_{N-1}
  compute_qk(num_iters - 1, qk1_ref)
  softmax_and_pv(num_iters - 2, qk0_ref)
  softmax_and_pv(num_iters - 1, qk1_ref)

  l = l_scratch_ref[...]
  l_inv = jnp.tile(1.0 / l, (1, head_dim_repeats))[..., :head_dim]
  o_ref[...] = (o_scratch_ref[...] * l_inv).astype(o_ref.dtype)


def _pallas_kernel(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    *,
    bq: int,
    bkv_compute: int,
) -> jax.Array:
  num_heads, seq_len, head_dim = q.shape
  grid = (num_heads, seq_len // bq)

  in_specs = [  # HBM->VMEM: K/V cached per head (4 MiB), only DMA on head change
      pl.BlockSpec((None, bq, head_dim), lambda h, i: (h, i, 0)),
      pl.BlockSpec((None, seq_len, head_dim), lambda h, i: (h, 0, 0)),
      pl.BlockSpec((None, seq_len, head_dim), lambda h, i: (h, 0, 0)),
  ]
  out_specs = pl.BlockSpec((None, bq, head_dim), lambda h, i: (h, i, 0))  # VMEM->HBM
  scratch_shapes = [
      pltpu.VMEM((bq, NUM_LANES), jnp.float32),  # M
      pltpu.VMEM((bq, NUM_LANES), jnp.float32),  # L
      pltpu.VMEM((bq, head_dim), jnp.float32),  # output
      pltpu.VMEM((bq, bkv_compute), jnp.float32),  # QK 0
      pltpu.VMEM((bq, bkv_compute), jnp.float32),  # QK 1
  ]

  return pl.pallas_call(
      functools.partial(
          _forward_kernel,
          seq_len=seq_len,
          bq=bq,
          bkv_compute=bkv_compute,
          head_dim=head_dim,
      ),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=0,
          in_specs=in_specs,
          out_specs=out_specs,
          grid=grid,
          scratch_shapes=scratch_shapes,
      ),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel", "parallel"),
      ),
      out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
      name="mha_kv_cached_pipe2_noalias_unroll_exp2_fwd",
  )(q, k, v)
