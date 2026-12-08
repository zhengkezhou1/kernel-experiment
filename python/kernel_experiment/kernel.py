import functools
import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np

NUM_LANES = 128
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
    # Ping-pong pipeline buffers (VMEM)
    qk_scratch_ref,
    s_scratch_ref,
    alpha_scratch_ref,
    *,
    seq_len: int,
    bq: int,
    bkv_compute: int,
    head_dim: int,
):
  head_dim_repeats = pl.cdiv(head_dim, NUM_LANES)
  bkv_repeats = bkv_compute // NUM_LANES
  num_iters = seq_len // bkv_compute
  assert num_iters >= 2, f"3-stage pipeline requires num_iters >= 2, got {num_iters}"

  o_scratch_ref[...] = jnp.zeros_like(o_scratch_ref)
  m_scratch_ref[...] = jnp.full_like(m_scratch_ref, DEFAULT_MASK_VALUE)
  l_scratch_ref[...] = jnp.zeros_like(l_scratch_ref)

  def compute_qk(idx, dst_slot):
    slice_k = pl.ds(idx * bkv_compute, bkv_compute)
    q = q_ref[...]
    k = k_ref[slice_k, :]
    qk_scratch_ref[dst_slot] = lax.dot_general(
        q, k, NT_DIM_NUMBERS, preferred_element_type=jnp.float32
    )

  def online_softmax(slot):
    qk = qk_scratch_ref[slot]
    m_prev = m_scratch_ref[...]
    l_prev = l_scratch_ref[...]

    m_curr = qk.max(axis=-1)[:, None]
    m_next = jnp.maximum(m_prev, m_curr)

    s_curr = jnp.exp(qk - jnp.tile(m_next, (1, bkv_repeats)))
    l_curr = lax.broadcast_in_dim(s_curr.sum(axis=-1), l_prev.shape, (0,))

    alpha = jnp.exp(m_prev - m_next)
    l_next = l_curr + alpha * l_prev
    m_scratch_ref[...] = m_next
    l_scratch_ref[...] = l_next
    s_scratch_ref[slot] = s_curr
    alpha_scratch_ref[slot] = alpha

  def update_pv(idx, src_slot):
    slice_v = pl.ds(idx * bkv_compute, bkv_compute)
    s_prev = s_scratch_ref[src_slot]
    alpha_prev = alpha_scratch_ref[src_slot]
    v = v_ref[slice_v, :].astype(jnp.float32)
    o_curr = lax.dot_general(
        s_prev, v, NN_DIM_NUMBERS, preferred_element_type=jnp.float32
    )
    alpha_o = jnp.tile(alpha_prev, (1, head_dim_repeats))[..., :head_dim]
    o_scratch_ref[...] = alpha_o * o_scratch_ref[...] + o_curr

  # Prologue: fill stages 0 and 1 in ping-pong VMEM slots
  compute_qk(0, 0)
  online_softmax(0)
  compute_qk(1, 1)

  # Steady-state 3-stage pipeline (no loop-carried tensors):
  #   cur = i & 1, alt = cur ^ 1
  #   Stage 1 (MXU): QK_{i+1} -> qk[alt]
  #   Stage 3 (MXU): PV_{i-1} <- s[alt], alpha[alt]
  #   Stage 2 (VPU): Softmax_i <- qk[cur] -> s[cur], alpha[cur]
  def body(i, _):
    cur = i & 1
    alt = cur ^ 1
    compute_qk(i + 1, alt)
    update_pv(i - 1, alt)
    online_softmax(cur)

  lax.fori_loop(1, num_iters - 1, body, None)

  # Epilogue: drain PV_{N-2}, Softmax_{N-1}, PV_{N-1}
  last_slot = (num_iters - 1) & 1
  prev_slot = last_slot ^ 1
  update_pv(num_iters - 2, prev_slot)
  online_softmax(last_slot)
  update_pv(num_iters - 1, last_slot)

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
      pltpu.VMEM((2, bq, bkv_compute), jnp.float32),  # QK ping-pong
      pltpu.VMEM((2, bq, bkv_compute), jnp.float32),  # S ping-pong
      pltpu.VMEM((2, bq, NUM_LANES), jnp.float32),  # alpha ping-pong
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
      name="mha_kv_cached_pipe3_vmem_fwd",
  )(q, k, v)
