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
    *,
    grid_width: int,
    bq: int,
    bkv: int,
    bkv_compute: int,
    head_dim: int,
):
  j = pl.program_id(2)
  head_dim_repeats = pl.cdiv(head_dim, NUM_LANES)
  bkv_repeats = bkv_compute // NUM_LANES

  @pl.when(j == 0)
  def init():
    o_scratch_ref[...] = jnp.zeros_like(o_scratch_ref)
    m_scratch_ref[...] = jnp.full_like(m_scratch_ref, DEFAULT_MASK_VALUE)
    l_scratch_ref[...] = jnp.zeros_like(l_scratch_ref)

  def body(kv_compute_index, _):
    slice_k = pl.ds(kv_compute_index * bkv_compute, bkv_compute)
    m_prev = m_scratch_ref[...]
    l_prev = l_scratch_ref[...]

    q = q_ref[...]
    k = k_ref[slice_k, :]
    qk = lax.dot_general(
        q, k, NT_DIM_NUMBERS, preferred_element_type=jnp.float32
    )

    m_curr = qk.max(axis=-1)[:, None]
    m_next = jnp.maximum(m_prev, m_curr)

    s_curr = jnp.exp(qk - jnp.tile(m_next, (1, bkv_repeats)))
    l_curr = lax.broadcast_in_dim(s_curr.sum(axis=-1), l_prev.shape, (0,))

    alpha = jnp.exp(m_prev - m_next)
    l_next = l_curr + alpha * l_prev
    m_scratch_ref[...] = m_next
    l_scratch_ref[...] = l_next

    v = v_ref[slice_k, :].astype(jnp.float32)
    o_curr = lax.dot_general(
        s_curr, v, NN_DIM_NUMBERS, preferred_element_type=jnp.float32
    )

    alpha_o = jnp.tile(alpha, (1, head_dim_repeats))[..., :head_dim]
    o_scratch_ref[...] = alpha_o * o_scratch_ref[...] + o_curr

  num_iters = bkv // bkv_compute
  lax.fori_loop(0, num_iters, body, None, unroll=True)

  @pl.when(j == grid_width - 1)
  def end():
    l = l_scratch_ref[...]
    l_inv = jnp.tile(1.0 / l, (1, head_dim_repeats))[..., :head_dim]
    o_ref[...] = (o_scratch_ref[...] * l_inv).astype(o_ref.dtype)


def _pallas_kernel(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    *,
    bq: int,
    bkv: int,
    bkv_compute: int,
) -> jax.Array:
  num_heads, seq_len, head_dim = q.shape
  grid_width = seq_len // bkv
  grid = (num_heads, seq_len // bq, grid_width)

  in_specs = [  # HBM->VMEM
      pl.BlockSpec((None, bq, head_dim), lambda h, i, j: (h, i, 0)),
      pl.BlockSpec((None, bkv, head_dim), lambda h, i, j: (h, j, 0)),
      pl.BlockSpec((None, bkv, head_dim), lambda h, i, j: (h, j, 0)),
  ]
  out_specs = pl.BlockSpec((None, bq, head_dim), lambda h, i, j: (h, i, 0))  # VMEM->HBM
  scratch_shapes = [
      pltpu.VMEM((bq, NUM_LANES), jnp.float32),  # M
      pltpu.VMEM((bq, NUM_LANES), jnp.float32),  # L
      pltpu.VMEM((bq, head_dim), jnp.float32),  # output
  ]

  return pl.pallas_call(
      functools.partial(
          _forward_kernel,
          grid_width=grid_width,
          bq=bq,
          bkv=bkv,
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
          dimension_semantics=("parallel", "arbitrary", "arbitrary"),
      ),
      out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
      name="mha_baseline_fwd",
  )(q, k, v)
