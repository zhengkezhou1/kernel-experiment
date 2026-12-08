import functools

import jax
from jax.experimental import topologies
import jax.numpy as jnp
from jax.sharding import SingleDeviceSharding
from kernel_experiment.kernel import _pallas_kernel

topo = topologies.get_topology_desc(topology_name="tpu7x=2x2x1", platform="tpu")
sh = SingleDeviceSharding(topo.devices[0])

num_heads = 16
seq_len = 8192
head_dim = 128
dtype = jnp.bfloat16
bq = 512
bkv = 512
bkv_compute = 512

q = jax.ShapeDtypeStruct((num_heads, seq_len, head_dim), dtype=dtype, sharding=sh)
k = jax.ShapeDtypeStruct((num_heads, seq_len, head_dim), dtype=dtype, sharding=sh)
v = jax.ShapeDtypeStruct((num_heads, seq_len, head_dim), dtype=dtype, sharding=sh)

fn = functools.partial(_pallas_kernel, bq=bq, bkv=bkv, bkv_compute=bkv_compute)
jax.jit(fn, out_shardings=sh).lower(q, k, v).compile()
