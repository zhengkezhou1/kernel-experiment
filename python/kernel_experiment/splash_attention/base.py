"""Minimal base types for vendored Tokamax Splash Attention."""

import enum
import math
from typing import Any, Final, NamedTuple
import jax
import jax.numpy as jnp
import numpy as np

DEFAULT_MASK_VALUE: Final[float] = -0.7 * float(
    np.finfo(np.dtype("float32")).max
)
LOG2E = math.log2(math.e)


class SegmentIds(NamedTuple):
  q: jax.Array
  kv: jax.Array


SplashResidualsType = tuple[jax.Array, jax.Array]
SplashCustomReturnType = jax.Array | tuple[jax.Array, dict[str, jax.Array]]


class QuantizationStrategy(enum.IntEnum):
  UNQUANTIZED = enum.auto()
  CAST = enum.auto()
  PER_TENSOR = enum.auto()
  PER_AXIS = enum.auto()


def apply_quantization(
    x: jax.Array,
    quant_dtype: Any,
    strategy: QuantizationStrategy,
    contract_axis: int = -1,
    apply_log2e_scaling: bool = False,
) -> tuple[jax.Array, jax.Array | None]:
  if apply_log2e_scaling:
    x = x * LOG2E
  if strategy == QuantizationStrategy.UNQUANTIZED:
    return x, None
  raise NotImplementedError(f"Unsupported quantization strategy: {strategy}")
