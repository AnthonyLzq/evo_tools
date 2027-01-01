from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator, List, Sequence, TypeVar, Union

import numpy as np

T = TypeVar('T')
_RNG: ContextVar[np.random.Generator] = ContextVar(
  'evo_tools_rng',
  default = np.random.default_rng()
)


@contextmanager
def seeded_random_generator(random_seed: Union[int, None]) -> Iterator[None]:
  """
  Context manager to use a seeded generator only inside of its block. The
  previous generator is restored at the end, even if the block fails. Without a
  seed, the current generator is kept.

  Args:
    random_seed (Union[int, None]):
      Seed for the generator used inside of the block.
  """
  if random_seed is None:
    yield
    return

  token = _RNG.set(np.random.default_rng(random_seed))

  try:
    yield
  finally:
    _RNG.reset(token)

def random_probability() -> float:
  return float(_RNG.get().random())

def randint_inclusive(lower_bound: int, upper_bound: int) -> int:
  return int(_RNG.get().integers(lower_bound, upper_bound + 1))

def choice_from(items: Sequence[T]) -> T:
  return items[randint_inclusive(0, len(items) - 1)]

def sample_without_replacement(items: Sequence[T], size: int) -> List[T]:
  if size == 0:
    return []

  indexes = _RNG.get().choice(len(items), size = size, replace = False)

  return [items[int(index)] for index in np.atleast_1d(indexes)]

def sample_with_replacement(items: Sequence[T], size: int) -> List[T]:
  if size == 0:
    return []

  indexes = _RNG.get().choice(len(items), size = size, replace = True)

  return [items[int(index)] for index in np.atleast_1d(indexes)]

def sample_index_pairs_by_probabilities(
  population_size: int,
  pair_count: int,
  probabilities: np.ndarray
) -> np.ndarray:
  if pair_count == 0:
    return np.empty((0, 2), dtype = int)

  return _RNG.get().choice(
    population_size,
    size = (pair_count, 2),
    p = probabilities
  )
