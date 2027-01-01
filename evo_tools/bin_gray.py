from decimal import Decimal
from functools import lru_cache
from math import isclose, log2
from typing import Dict, List, Optional, Tuple, Union

from evo_tools.randomness import randint_inclusive, sample_without_replacement

# These values are needed for every decoded number, but they only depend on the
# range and the precision of each variable.
_CACHE_SIZE = 1024

def _to_decimal(number: Union[float, int]) -> Decimal:
  return Decimal(number) if isinstance(number, int) else Decimal(repr(float(number)))

@lru_cache(maxsize = _CACHE_SIZE)
def _steps_per_unit(precision: Union[float, int]) -> int:
  return round(1 / precision)

@lru_cache(maxsize = _CACHE_SIZE)
def _is_decimal_fraction(precision: Union[float, int]) -> bool:
  steps = _steps_per_unit(precision)

  return isclose(steps * precision, 1) and (steps == 1 or steps % 10 == 0)

@lru_cache(maxsize = _CACHE_SIZE)
def _decimal_places(precision: Union[float, int]) -> int:
  exponent = _to_decimal(precision).normalize().as_tuple().exponent

  return max(-int(exponent), 0)

@lru_cache(maxsize = _CACHE_SIZE)
def _last_index(
  x0: Union[float, int],
  xf: Union[float, int],
  precision: Union[float, int]
) -> int:
  """
  Function to get the index of the last number of a range, starting from 0.

  It uses decimals because the floating point result can be just below the exact
  one, which drops the upper bound. For example, 1.13 * 100 is
  112.99999999999999. The tolerance does the same for bounds that already come
  from a floating point operation.
  """
  steps = (_to_decimal(xf) - _to_decimal(x0)) * _steps_per_unit(precision)

  return int(steps + Decimal('1e-6'))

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

  return bits

def range_of_numbers_binary_and_gray(
  rng: Tuple[Union[float, int], Union[float, int]],
  precision: Union[float, int],
  population_sample: Optional[int] = None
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

  if x0 >= xf:
    raise Exception(f'Bad range, {xf} must be greater than {x0}.')

  if precision <= 0 or precision > 1:
    raise Exception('Precision can be only a positive decimal fraction between <0, 1].')

  if not _is_decimal_fraction(precision):
    raise Exception(f'Bad precision: {precision} should be a positive decimal fraction or 1.')

  p10 = _steps_per_unit(precision)
  n_decimal_digits = _decimal_places(precision)
  bits = number_of_bits_for_a_range(rng, precision, False)
  numbers: List[str] = []
  total_numbers = _last_index(x0, xf, precision) + 1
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
    index = round(i / p10 + x0, n_decimal_digits)
    numbers.append(
      f"{format(index, f'.{n_decimal_digits}f') if index != 0 else str(index * index) + str(0) * (n_decimal_digits - 1)};{format_to_n_bits(int_to_binary(i), bits)};{format_to_n_bits(int_to_gray(i), bits)}"
    )

  return numbers, bits

def binary_to_float(
  b: str,
  numbers: Dict[str, str],
  rng: Tuple[Union[float, int], Union[float, int]],
  precision: float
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

  Raises:
    Exception: when the binary does not belong to the given range.

  Returns:
    str: the given range with the three possible representations ; separated in
    the following format: ['float;binary;gray'].
  """
  if b in numbers:
    return get_float_from_custom_representation(numbers[b])

  x0, xf = rng

  if x0 >= xf:
    raise Exception(f'Bad range, {xf} must be greater than {x0}.')

  if precision <= 0 or precision > 1:
    raise Exception('Precision can be only a positive decimal fraction between <0, 1].')

  if not _is_decimal_fraction(precision):
    raise Exception(f'Bad precision: {precision} should be a positive decimal fraction or 1.')

  p10 = _steps_per_unit(precision)
  n_decimal_digits = _decimal_places(precision)
  max_index = _last_index(x0, xf, precision)
  integer_value = binary_to_int(b)

  if integer_value < 0 or integer_value > max_index:
    raise Exception(
      f'Bad input: {b} is not in the discrete range: {rng} with precision: {precision}'
    )

  value = round(x0 + integer_value / p10, n_decimal_digits)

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
