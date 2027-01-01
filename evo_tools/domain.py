from typing import List, Tuple, Union

from evo_tools.bin_gray import GRID_STARTS, range_of_numbers_binary_and_gray
from evo_tools.models import SubPopulation


def build_sub_populations(
  ranges: List[Tuple[Union[float, int], Union[float, int]]],
  precision: Union[float, int],
  sample_size: int,
  grid_start: str = GRID_STARTS[0]
) -> List[SubPopulation]:
  sub_populations: List[SubPopulation] = []

  for rng in ranges:
    sub_population_range, bits = range_of_numbers_binary_and_gray(
      rng,
      precision,
      sample_size,
      grid_start
    )
    sub_populations.append(
      SubPopulation(rng, sub_population_range, bits, grid_start)
    )

  return sub_populations

def validate_variable_count(
  variables_array: List[str],
  sub_populations: List[SubPopulation]
) -> None:
  if len(variables_array) != len(sub_populations):
    raise Exception('Variables size does not match the number of ranges')
