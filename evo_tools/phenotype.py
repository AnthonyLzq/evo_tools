from math import isfinite
from typing import Dict, List, Sequence, Tuple, Union

from sympy import exp

from evo_tools.bin_gray import binary_to_float, binary_to_gray, format_to_n_bits
from evo_tools.helpers import evaluate_function, sub_strings_by_array
from evo_tools.models import Individual, SubPopulation

def decode_binary_segments(
  binaries: List[str],
  sub_populations: List[SubPopulation],
  precision: Union[float, int]
) -> Tuple[List[str], List[float]]:
  decoded_strings: List[str] = []
  decoded_numbers: List[float] = []

  for i, binary in enumerate(binaries):
    decoded_string = binary_to_float(
      binary,
      sub_populations[i].numbers_dict,
      sub_populations[i].rng,
      precision,
      sub_populations[i].grid_start
    )
    decoded_strings.append(decoded_string)
    decoded_numbers.append(float(decoded_string))

  return decoded_strings, decoded_numbers

def _gray_from_binary_segments(binaries: List[str]) -> str:
  # Each variable has its own gray code, so the segments are converted one by one.
  return ''.join(
    format_to_n_bits(binary_to_gray(binary), len(binary))
    for binary in binaries
  )

def _numbers_repr_from_decoded_strings(decoded_strings: List[str]) -> str:
  return '[' + ', '.join(decoded_strings) + ']'

def chromosome_to_numbers_repr(
  binary_or_gray: str,
  bits: Sequence[int],
  sub_populations: List[SubPopulation],
  precision: Union[float, int]
) -> str:
  binaries = sub_strings_by_array(binary_or_gray, bits)
  decoded_strings, _ = decode_binary_segments(binaries, sub_populations, precision)

  return _numbers_repr_from_decoded_strings(decoded_strings)

def build_individual(
  binaries: List[str],
  bits: Sequence[int],
  sub_populations: List[SubPopulation],
  precision: Union[float, int],
  parsed_function,
  variables_array: List[str],
  numbers_repr: Union[str, None] = None
) -> Individual:
  binary = ''.join(binaries)

  if numbers_repr is None:
    numbers_repr = chromosome_to_numbers_repr(
      binary,
      bits,
      sub_populations,
      precision
    )

  return Individual(
    binary,
    _gray_from_binary_segments(binaries),
    0,
    bits,
    numbers_repr,
    parsed_function,
    variables_array
  )

def build_individual_if_valid(
  binary: str,
  bits: Sequence[int],
  sub_populations: List[SubPopulation],
  precision: Union[float, int],
  parsed_function,
  variables_array: List[str]
) -> Union[Individual, None]:
  binaries = sub_strings_by_array(binary, bits)

  try:
    decoded_strings, _ = decode_binary_segments(
      binaries,
      sub_populations,
      precision
    )
  except Exception:
    return None

  return build_individual(
    binaries,
    bits,
    sub_populations,
    precision,
    parsed_function,
    variables_array,
    numbers_repr = _numbers_repr_from_decoded_strings(decoded_strings)
  )

def decode_individual(
  individual: Individual,
  sub_populations: List[SubPopulation],
  precision: Union[float, int]
) -> Tuple[List[str], List[float]]:
  binaries = sub_strings_by_array(
    individual.get_binary(),
    individual.get_bits_tuple()
  )
  try:
    _, decoded_numbers = decode_binary_segments(
      binaries,
      sub_populations,
      precision
    )
  except Exception:
    return binaries, []

  return binaries, decoded_numbers

def build_solution(
  floats: Sequence[float],
  parsed_function,
  variables_array: List[str]
) -> Tuple[Dict[str, float], exp]:
  if len(floats) == 0:
    raise Exception('Something went wrong')

  function = evaluate_function(parsed_function, variables_array, floats)
  solution: Dict[str, float] = {}

  for i, variable in enumerate(variables_array):
    solution[variable] = floats[i]

  return solution, function

def _evaluate_objective_if_defined(
  objective_function,
  values: Sequence[float]
) -> Union[float, None]:
  """
  Function to evaluate the objective only where it is a finite real number. It
  returns None for divisions by zero, math domain errors, overflows, complex
  numbers and infinite values.
  """
  try:
    objective_value = float(objective_function(*values))
  except (ArithmeticError, TypeError, ValueError):
    return None

  return objective_value if isfinite(objective_value) else None

def evaluate_individual_objective(
  individual: Individual,
  index: int,
  sub_populations: List[SubPopulation],
  precision: Union[float, int],
  objective_function,
  should_print: bool = False
) -> Union[float, None]:
  chromosome = individual.get_binary()
  decoded_numbers = individual.get_numbers_tuple()

  if should_print:
    print(f'Chromosome {index}: {chromosome}')
    binaries, decoded_numbers = decode_individual(
      individual,
      sub_populations,
      precision
    )

  if should_print:
    print(f'  gens: {binaries}')
    print(f'  fens: {decoded_numbers}')

  if should_print and len(binaries) != len(decoded_numbers):
    print(f'  fitness: Fail\n')

    return None

  objective_value = _evaluate_objective_if_defined(
    objective_function,
    decoded_numbers
  )

  if should_print:
    print(f'  fitness: {"Fail" if objective_value is None else objective_value}\n')

  return objective_value
