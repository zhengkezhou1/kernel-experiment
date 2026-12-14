import functools

import jax
from jax.experimental import topologies
from jax.experimental.layout import Format, Layout
import jax.numpy as jnp
from jax.sharding import SingleDeviceSharding
from kernel_experiment.kernel import SplashConfig, _pallas_kernel

topo = topologies.get_topology_desc(topology_name="tpu7x=2x2x1", platform="tpu")
sh = SingleDeviceSharding(topo.devices[0])
fmt = Format(Layout.AUTO, sh)

num_heads = 8
q_len = 32768
kv_len = 1048576
head_dim = 72
dtype = jnp.bfloat16
config = SplashConfig(bq=512, bkv=512, bkv_compute=512, seg_len=400)

q = jax.ShapeDtypeStruct((num_heads, q_len, head_dim), dtype=dtype, sharding=sh)
k = jax.ShapeDtypeStruct((num_heads, kv_len, head_dim), dtype=dtype, sharding=sh)
v = jax.ShapeDtypeStruct((num_heads, kv_len, head_dim), dtype=dtype, sharding=sh)
q_segment_ids = jax.ShapeDtypeStruct((q_len,), dtype=jnp.int32, sharding=sh)
kv_segment_ids = jax.ShapeDtypeStruct((kv_len,), dtype=jnp.int32, sharding=sh)

fn = functools.partial(_pallas_kernel, config=config)
jax.jit(fn, in_shardings=fmt, out_shardings=fmt).lower(
    q, k, v, q_segment_ids, kv_segment_ids
).compile()
