from decimal import ROUND_CEILING, Decimal
from functools import lru_cache
from math import isclose, log2, ulp
from typing import Dict, List, Optional, Tuple, Union

from evo_tools.randomness import randint_inclusive, sample_without_replacement

GRID_STARTS = (
  'rounded',
  'exact'
)

def _to_decimal(number: Union[float, int]) -> Decimal:
  return Decimal(number) if isinstance(number, int) else Decimal(repr(float(number)))

def _rounding_error(bound: Union[float, int]) -> Decimal:
  """
  Function to get the error that a bound can have when it comes from a floating
  point operation. For example, 0.1 + 0.2 is 0.30000000000000004. It is relative
  to the bound, so that bounds such as 1e-9 are not taken as 0.
  """
  return Decimal(0) if isinstance(bound, int) else 4 * Decimal(ulp(float(bound)))

def _steps_per_unit(precision: Union[float, int]) -> int:
  return round(1 / precision)

def _is_decimal_fraction(precision: Union[float, int]) -> bool:
  steps = _steps_per_unit(precision)

  return isclose(steps * precision, 1) and (steps == 1 or steps % 10 == 0)

def _decimal_places(number: Decimal) -> int:
  return max(-int(number.normalize().as_tuple().exponent), 0)

# Every decoded number needs its grid, but there is only one for each variable.
@lru_cache(maxsize = 1024)
def _build_grid(
  x0: Union[float, int],
  xf: Union[float, int],
  precision: Union[float, int],
  grid_start: str
) -> Tuple[float, int, int, int]:
  """
  Function to get the numbers that represent a range. It uses decimals because
  the floating point result can be just below the exact one, which drops the
  upper bound. For example, 1.13 * 100 is 112.99999999999999.

  Args:
    x0 (Union[float, int]): lower bound.
    xf (Union[float, int]): upper bound.
    precision (Union[float, int]): distance between two consecutive numbers.
    grid_start (str): one of GRID_STARTS.

  Returns:
    Tuple[float, int, int, int]: first number, steps per unit, decimal places of
    the numbers and index of the last one, starting from 0.
  """
  if grid_start not in GRID_STARTS:
    raise ValueError('Grid start not allowed')

  if x0 >= xf:
    raise Exception(f'Bad range, {xf} must be greater than {x0}.')

  if precision <= 0 or precision > 1:
    raise Exception('Precision can be only a positive decimal fraction between <0, 1].')

  if not _is_decimal_fraction(precision):
    raise Exception(f'Bad precision: {precision} should be a positive decimal fraction or 1.')

  step = _to_decimal(precision)
  first_number = _to_decimal(x0)
  decimal_places = _decimal_places(step)

  if grid_start == GRID_STARTS[0]:
    unit = Decimal(1).scaleb(-decimal_places)
    units = (first_number - _rounding_error(x0)) / unit
    first_number = units.to_integral_value(rounding = ROUND_CEILING) * unit
  else:
    decimal_places = max(decimal_places, _decimal_places(first_number))

  steps_per_unit = _steps_per_unit(precision)
  last_bound = _to_decimal(xf) + _rounding_error(xf)
  steps = (last_bound - first_number) * steps_per_unit

  if steps < 0:
    raise ValueError(
      f'There are no rounded numbers between {x0} and {xf} with precision: '
      f"{precision}. Use a smaller precision or grid_start = 'exact'"
    )

  return float(first_number), steps_per_unit, decimal_places, int(steps)

def binary_to_int(b: str) -> int:
  """
  Function to change binary to integer.

  Args:
    b (str): Binary expressed in str.

  Returns:
    int: binary expressed in integer.
  """
  return int(b, 2)

def binary_to_gray(b: str) -> str:
  """
  Function to change a binary to gray.

  Args:
    b (str): Binary expressed in str.

  Returns:
    str: binary expressed in gray
  """
  n = binary_to_int(b)
  n ^= (n >> 1)

  return bin(n)[2:]

def int_to_binary(n: int) -> str:
  """
  Function to change a integer to binary.

  Args:
    n (int)

  Returns:
    str: integer expressed in binary
  """
  b = bin(n)[2:]

  return b

def int_to_gray(n: int) -> str:
  """
  Function to change a integer to gray

  Args:
    n (int)

  Returns:
    str: integer expressed in gray
  """
  b = bin(n)[2:]
  g = binary_to_gray(b)

  return g

def gray_to_binary(gray: str, bits: int):
  n = int(gray, 2) # convert to int
  mask = n

  while mask != 0:
      mask >>= 1
      n ^= mask

  return format_to_n_bits(bin(n)[2:], bits)

def format_to_n_bits(binary: str, bits: int) -> str:
  """
  Function to change the format of a binary to a fixed format. It adds 0s at the
  beginning if it is required. For example, if ('101', 4) is the input, then
  '0101' will be the output.

  Args:
    binary (str): Binary number to be formatted expressed in string

    bits (int): Minimal length required for the binary

  Returns:
    str: Binary number formatted with bits - 1 zeros on the left
  """
  l = len(binary)
  formatted_binary = str(0) * (bits - l) + binary

  return formatted_binary

def number_of_bits_for_a_range(
  rng: Tuple[Union[float, int], Union[float, int]],
  precision: Union[float, int],
  validate = True
):
  x0, xf = rng

  if validate:
    if x0 >= xf:
      raise Exception(f'Bad range, {xf} must be greater than {x0}.')

    if precision <= 0 or precision > 1:
      raise Exception('Precision can be only a positive decimal fraction between <0, 1].')

    if not _is_decimal_fraction(precision):
      raise Exception(f'Bad precision: {precision} must be a positive decimal fraction or 1.')

  bits = int(round((log2((xf - x0) * _steps_per_unit(precision)) + 0.9)))

  # A range smaller than the precision has only one number.
  return max(bits, 1)

def range_of_numbers_binary_and_gray(
  rng: Tuple[Union[float, int], Union[float, int]],
  precision: Union[float, int],
  population_sample: Optional[int] = None,
  grid_start: str = GRID_STARTS[0]
) -> Tuple[List[str], int]:
  """
  Function to create a list of str which contains the three representation of
  every number ; separated. For example, given a range [-1, 1] and a precision
  of 0.1, these function will return something like:
  ['float;binary;gray']

  Args:
    rng (Tuple[Union[float, int], Union[float, int]]):
      Closed interval where the list will be created.

    precision (Union[float, int]):
      Decimal fraction in case of floats, 1 if only integers are need it.

    grid_start (str):
      Where the numbers of the range start: 'rounded' for the first number of the
      range with as many decimals as the precision, or 'exact' for its lower
      bound. Defaults to 'rounded'.

  Raises:
    Exception: when the given precision is neither 1 nor a decimal fraction.

  Returns:
    Tuple[List[str], int]:
      In the first position contains the given range with the three possible
      representations (float, binary and gray).

      In the second position contains the number of bits that are used to represent
      the given float or integer numbers in binary.
  """
  x0, xf = rng
  first_number, p10, n_decimal_digits, last_index = _build_grid(
    x0,
    xf,
    precision,
    grid_start
  )
  bits = number_of_bits_for_a_range(rng, precision, False)
  numbers: List[str] = []
  total_numbers = last_index + 1
  if population_sample is None:
    aux = list(range(total_numbers))
  else:
    sample_size = min(population_sample, total_numbers)

    if sample_size == 1:
      aux = [0]
    else:
      aux = [
        (i * (total_numbers - 1)) // (sample_size - 1)
        for i in range(sample_size)
      ]

  for i in aux:
    index = round(i / p10 + first_number, n_decimal_digits)
    numbers.append(
      f"{format(index, f'.{n_decimal_digits}f') if index != 0 else str(index * index) + str(0) * (n_decimal_digits - 1)};{format_to_n_bits(int_to_binary(i), bits)};{format_to_n_bits(int_to_gray(i), bits)}"
    )

  return numbers, bits

def binary_to_float(
  b: str,
  numbers: Dict[str, str],
  rng: Tuple[Union[float, int], Union[float, int]],
  precision: float,
  grid_start: str = GRID_STARTS[0]
) -> str:
  """
  Function to change a binary to a float in a given range with a given precision.

  Args:
    b (str):
      Binary number to change.

    rng (Tuple[Union[float, int], Union[float, int]]):
      Interval where b presumably belongs.

    precision (float):
      Decimal fraction in case of floats, 1 if only integers are need it.

    grid_start (str):
      Where the numbers of the range start: 'rounded' for the first number of the
      range with as many decimals as the precision, or 'exact' for its lower
      bound. Defaults to 'rounded'.

  Raises:
    Exception: when the binary does not belong to the given range.

  Returns:
    str: the given range with the three possible representations ; separated in
    the following format: ['float;binary;gray'].
  """
  if b in numbers:
    return get_float_from_custom_representation(numbers[b])

  x0, xf = rng
  first_number, p10, n_decimal_digits, last_index = _build_grid(
    x0,
    xf,
    precision,
    grid_start
  )
  integer_value = binary_to_int(b)

  if integer_value < 0 or integer_value > last_index:
    raise Exception(
      f'Bad input: {b} is not in the discrete range: {rng} with precision: {precision}'
    )

  value = round(first_number + integer_value / p10, n_decimal_digits)

  return f"{format(value, f'.{n_decimal_digits}f') if value != 0 else str(value * value) + str(0) * (n_decimal_digits - 1)}"

def mutate_n_bits_from_binary_or_gray(b: str, n: int = 1) -> str:
  """
  Function to change n bits from a given binary.

  Args:
    b (str): binary or gray to mutate.
    n (int): number of bits to mutate. Default to 1.

  Returns:
    str: binary with n bits changed.
  """
  if n < 0 or n > len(b):
    raise ValueError('Number of bits to mutate must be between 0 and the binary length')

  new_b = list(b)
  pos_bits = sample_without_replacement(range(len(b)), n)

  for pos_bit in pos_bits:
    new_b[pos_bit] = '0' if new_b[pos_bit] == '1' else '1'

  return ''.join(new_b)

def mutation_binary_or_gray_by_flipping(b: str) -> str:
  """
  Function to mutate an uncertain number of bits based on a probability.

  Args:
    b (str): binary or gray to mutate.

  Returns:
    str: binary or gray with n bits changed.
  """

  new_b = ''

  for bit in b:
    new_bit = bit

    if randint_inclusive(0, 1) == 1:
      new_bit = '0' if bit == '1' else '1'

    new_b += new_bit

  return new_b

def generate_random_binary_with_a_len(len: int) -> str:
  new_binary = ''

  for _ in range(len):
    new_binary += str(randint_inclusive(0, 1))

  return new_binary

def get_float_from_custom_representation(number: str) -> str:
  return number.split(';')[0]

def get_binary_from_custom_representation(number: str) -> str:
  return number.split(';')[1]

def get_gray_from_custom_representation(number: str) -> str:
  return number.split(';')[2]
