import pytest
from evo_tools import bin_gray
from math import log, log2, pi
from typing import List, Tuple, Union
from unittest.mock import patch

@pytest.mark.parametrize(
  'binary, integer',
  [
    ('10', 2),
    ('1011', 11),
    ('0', 0)
  ]
)
def test_binary_to_int(binary: str, integer: int) -> None:
  assert bin_gray.binary_to_int(binary) == integer

@pytest.mark.parametrize(
  'binary, gray',
  [
    ('0', '0'),
    ('1', '1'),
    ('10', '11'),
    ('11', '10'),
    ('110', '101'),
    ('1011', '1110'),
    ('10010111011', '11011100110')
  ]
)
def test_binary_to_gray(binary: str, gray: str) -> None:
  assert bin_gray.binary_to_gray(binary) == gray

@pytest.mark.parametrize(
  'integer, binary',
  [
    (2, '10'),
    (11, '1011'),
    (0, '0'),
    (1211, '10010111011')
  ]
)
def test_int_to_binary(integer: int, binary: str) -> None:
  assert bin_gray.int_to_binary(integer) == binary

@pytest.mark.parametrize(
  'integer, gray',
  [
    (2, '11'),
    (11, '1110'),
    (0, '0'),
    (1211, '11011100110')
  ]
)
def test_int_to_gray(integer: int, gray: str) -> None:
  assert bin_gray.int_to_gray(integer) == gray

@pytest.mark.parametrize(
  'binary, bits, formatted_binary',
  [
    ('11', 3, '011'),
    ('1110', 8, '00001110'),
    ('101', 6, '000101')
  ]
)
def test_format_to_n_bits(
  binary: str,
  bits: int,
  formatted_binary: str
) -> None:
  assert bin_gray.format_to_n_bits(binary, bits) == formatted_binary

@pytest.mark.parametrize(
  'binary, result, distance',
  [
    ('1011011010101', bin_gray.mutate_n_bits_from_binary_or_gray('1011011010101'), 1),
    ('1011011101011', bin_gray.mutate_n_bits_from_binary_or_gray('1011011101011'), 1),
    ('1101010101011', bin_gray.mutate_n_bits_from_binary_or_gray('1101010101011'), 1)
  ]
)
def test_mutate_binary_or_gray(binary: str, result: str, distance: int) -> None:
  assert len(result) == len(binary)
  assert sum(a != b for a, b in zip(binary, result)) == distance

def test_mutate_binary_or_gray_changes_two_unique_bits() -> None:
  with patch(
    'evo_tools.bin_gray.sample_without_replacement',
    return_value = [0, 2]
  ):
    result = bin_gray.mutate_n_bits_from_binary_or_gray('1010', 2)

  assert result == '0000'

def test_mutate_binary_or_gray_rejects_more_bits_than_available() -> None:
  with pytest.raises(ValueError, match = 'binary length'):
    bin_gray.mutate_n_bits_from_binary_or_gray('10', 3)

@pytest.mark.parametrize(
  'rng, precision, validate',
  [
    ((0, 5), 0.1, True),
    ((0, 3), 0.1, True),
    ((-1, 4), 0.01, True)
  ]
)
def test_number_of_bits_for_a_range(
  rng: Tuple[Union[float, int], Union[float, int]],
  precision: Union[float, int],
  validate: bool
) -> None:
  x0, xf = rng
  p10 = pow(precision, -1) if precision != 1 else 1
  n_decimal_digits = int(round(log(p10, 10)))
  bits = int(round((log2((xf - x0) * pow(10, n_decimal_digits)) + 0.9)))

  assert bits == bin_gray.number_of_bits_for_a_range(rng, precision, validate)

@pytest.mark.parametrize(
  'rng, precision, validate',
  [
    ((0, -5), 0.1, True)
  ]
)
def test_number_of_bits_for_a_range_throw_bad_range_error(
  rng: Tuple[Union[float, int], Union[float, int]],
  precision: Union[float, int],
  validate: bool
) -> None:
  x0, xf = rng
  with pytest.raises(
    Exception,
    match = f'Bad range, {xf} must be greater than {x0}.'
  ):
    bin_gray.number_of_bits_for_a_range(rng, precision, validate)

@pytest.mark.parametrize(
  'rng, precision, validate',
  [
    ((0, 5), -0.1, True)
  ]
)
def test_number_of_bits_for_a_range_throw_precision_error_out_of_bounds(
  rng: Tuple[Union[float, int], Union[float, int]],
  precision: Union[float, int],
  validate: bool
) -> None:
  with pytest.raises(
    Exception,
    match = 'Precision can be only a positive decimal fraction between <0, 1].'
  ):
    bin_gray.number_of_bits_for_a_range(rng, precision, validate)

@pytest.mark.parametrize(
  'rng, precision, validate',
  [
    ((0, 5), 0.2, True)
  ]
)
def test_number_of_bits_for_a_range_throw_precision_error_precision_not_decimal(
  rng: Tuple[Union[float, int], Union[float, int]],
  precision: Union[float, int],
  validate: bool
) -> None:
  with pytest.raises(
    Exception,
    match = f'Bad precision: {precision} must be a positive decimal fraction or 1.'
  ):
    bin_gray.number_of_bits_for_a_range(rng, precision, validate)

@pytest.mark.parametrize(
  'rng, precision',
  [
    ((0, 5), -0.1)
  ]
)
def test_range_of_numbers_binary_and_gray_throw_precision_error_out_of_bounds(
  rng: Tuple[Union[float, int], Union[float, int]],
  precision: Union[float, int]
) -> None:
  with pytest.raises(
    Exception,
    match = 'Precision can be only a positive decimal fraction between <0, 1].'
  ):
    bin_gray.range_of_numbers_binary_and_gray(rng, precision)

@pytest.mark.parametrize(
  'rng, precision',
  [
    ((0, 5), 0.3)
  ]
)
def test_range_of_numbers_binary_and_gray_throw_precision_error_precision_not_decimal(
  rng: Tuple[Union[float, int], Union[float, int]],
  precision: Union[float, int]
) -> None:
  with pytest.raises(
    Exception,
    match = f'Bad precision: {precision} should be a positive decimal fraction or 1.'
  ):
    bin_gray.range_of_numbers_binary_and_gray(rng, precision)

@pytest.mark.parametrize(
  'rng, precision',
  [
    ((0, 5), 0.1),
    ((0, 3), 0.1),
    ((-1, 4), 0.01)
  ]
)
def test_range_of_numbers_binary_and_gray(
  rng: Tuple[Union[float, int], Union[float, int]],
  precision: Union[float, int]
) -> None:
  x0, xf = rng
  numbers, bits = bin_gray.range_of_numbers_binary_and_gray(rng, precision)

  calculated_bits = bin_gray.number_of_bits_for_a_range(rng, precision, False)
  len_numbers = int((xf - x0) / precision + 1)

  assert len_numbers == len(numbers) and bits == calculated_bits

def test_range_of_numbers_binary_and_gray_clips_requested_sample_size() -> None:
  numbers, _ = bin_gray.range_of_numbers_binary_and_gray((0, 5), 0.1, 80)

  assert len(numbers) == 51

def test_range_of_numbers_binary_and_gray_sampled_output_keeps_range_bounds() -> None:
  numbers, _ = bin_gray.range_of_numbers_binary_and_gray((0, 5), 0.1, 5)

  assert numbers[0].startswith('0.0;')
  assert numbers[-1].startswith('5.0;')
  assert len(numbers) == 5

@pytest.mark.parametrize(
  'binary, rng, precision, expected',
  [
    ('0', (-1, 4), 0.01, '-1.00'),
    ('1', (-1, 4), 0.01, '-0.99'),
    ('111110100', (-1, 4), 0.01, '4.00'),
    ('0', (2, 7), 0.1, '2.0'),
    ('1', (2, 7), 0.1, '2.1')
  ]
)
def test_binary_to_float_without_lookup_table(
  binary: str,
  rng: Tuple[Union[float, int], Union[float, int]],
  precision: Union[float, int],
  expected: str
) -> None:
  assert bin_gray.binary_to_float(binary, {}, rng, precision) == expected

@pytest.mark.parametrize(
  'rng, precision, expected_len, expected_last',
  [
    ((0, 0.57), 0.01, 58, '0.57'),
    ((0, 1.13), 0.01, 114, '1.13'),
    ((-1.1, 3.25), 0.01, 436, '3.25'),
    ((0, 1.139), 0.01, 114, '1.13')
  ]
)
def test_upper_bound_is_reachable(
  rng: Tuple[Union[float, int], Union[float, int]],
  precision: Union[float, int],
  expected_len: int,
  expected_last: str
) -> None:
  numbers, bits = bin_gray.range_of_numbers_binary_and_gray(rng, precision)
  last_number, last_binary, _ = numbers[-1].split(';')
  next_binary = bin_gray.format_to_n_bits(bin_gray.int_to_binary(expected_len), bits)

  assert len(numbers) == expected_len
  assert last_number == expected_last
  assert bin_gray.binary_to_float(last_binary, {}, rng, precision) == expected_last

  with pytest.raises(Exception, match = 'is not in the discrete range'):
    bin_gray.binary_to_float(next_binary, {}, rng, precision)

@pytest.mark.parametrize(
  'precision, expected_first_numbers, expected_len',
  [
    (0.05, ['0.00', '0.05', '0.10', '0.15'], 21),
    (0.02, ['0.00', '0.02', '0.04', '0.06'], 51),
    (0.025, ['0.000', '0.025', '0.050', '0.075'], 41),
    (0.005, ['0.000', '0.005', '0.010', '0.015'], 201),
    (0.00001, ['0.00000', '0.00001', '0.00002', '0.00003'], 100001)
  ]
)
def test_precision_that_divides_a_power_of_ten(
  precision: float,
  expected_first_numbers: List[str],
  expected_len: int
) -> None:
  numbers, bits = bin_gray.range_of_numbers_binary_and_gray((0, 1), precision)
  parsed_numbers = [number.split(';') for number in numbers]

  assert [number for number, _, _ in parsed_numbers[:4]] == expected_first_numbers
  assert float(parsed_numbers[-1][0]) == 1
  assert len(numbers) == expected_len
  assert bits == bin_gray.number_of_bits_for_a_range((0, 1), precision)
  assert all(len(binary) == len(gray) == bits for _, binary, gray in parsed_numbers)
  assert all(
    bin_gray.binary_to_float(binary, {}, (0, 1), precision) == number
    for number, binary, _ in parsed_numbers[:50]
  )

@pytest.mark.parametrize('precision', [0.7, 0.0333])
def test_precision_that_does_not_divide_a_power_of_ten_is_rejected(
  precision: float
) -> None:
  with pytest.raises(Exception, match = 'Bad precision'):
    bin_gray.number_of_bits_for_a_range((0, 1), precision)

  with pytest.raises(Exception, match = 'Bad precision'):
    bin_gray.range_of_numbers_binary_and_gray((0, 1), precision)

  with pytest.raises(Exception, match = 'Bad precision'):
    bin_gray.binary_to_float('0', {}, (0, 1), precision)

@pytest.mark.parametrize(
  'rng, precision, grid_start, expected_first, expected_last, expected_len',
  [
    ((0.04, 1), 0.1, 'rounded', '0.1', '1.0', 10),
    ((0.04, 1), 0.1, 'exact', '0.04', '0.94', 10),
    ((-0.06, 1), 0.1, 'rounded', '0.0', '1.0', 11),
    ((-0.06, 1), 0.1, 'exact', '-0.06', '0.94', 11),
    ((-pi, pi), 0.01, 'rounded', '-3.14', '3.14', 629),
    ((-pi, pi), 0.01, 'exact', '-3.141592653589793', '3.138407346410207', 629),
    ((1e-9, 1), 0.1, 'rounded', '0.1', '1.0', 10),
    ((0, 1 - 1e-9), 0.1, 'rounded', '0.0', '0.9', 10),
    ((0.1 + 0.2, 1), 0.1, 'rounded', '0.3', '1.0', 8),
    ((0, 1 - 0.9), 0.01, 'rounded', '0.00', '0.10', 11),
    ((2, 5), 1, 'rounded', '2', '5', 4),
    ((2, 5), 1, 'exact', '2', '5', 4),
    ((0.04, 0.11), 0.1, 'rounded', '0.1', '0.1', 1),
    ((0.04, 0.11), 0.1, 'exact', '0.04', '0.04', 1)
  ]
)
def test_grid_start_keeps_every_number_inside_of_the_range(
  rng: Tuple[Union[float, int], Union[float, int]],
  precision: Union[float, int],
  grid_start: str,
  expected_first: str,
  expected_last: str,
  expected_len: int
) -> None:
  numbers, bits = bin_gray.range_of_numbers_binary_and_gray(
    rng,
    precision,
    grid_start = grid_start
  )
  parsed_numbers = [number.split(';') for number in numbers]
  x0, xf = rng

  assert parsed_numbers[0][0] == expected_first
  assert parsed_numbers[-1][0] == expected_last
  assert len(numbers) == expected_len
  # Bounds such as 0.1 + 0.2 have a small floating point error.
  assert all(
    x0 - 1e-15 <= float(number) <= xf + 1e-15
    for number, _, _ in parsed_numbers
  )
  assert all(len(binary) == bits for _, binary, _ in parsed_numbers)
  assert all(
    bin_gray.binary_to_float(
      binary,
      {},
      rng,
      precision,
      grid_start = grid_start
    ) == number
    for number, binary, _ in parsed_numbers
  )

def test_grid_start_is_rounded_by_default() -> None:
  assert bin_gray.range_of_numbers_binary_and_gray(
    (0.04, 1),
    0.1
  ) == bin_gray.range_of_numbers_binary_and_gray(
    (0.04, 1),
    0.1,
    grid_start = 'rounded'
  )
  assert bin_gray.binary_to_float('0', {}, (0.04, 1), 0.1) == '0.1'

def test_range_without_rounded_numbers_is_rejected() -> None:
  with pytest.raises(ValueError, match = "grid_start = 'exact'"):
    bin_gray.range_of_numbers_binary_and_gray((0.04, 0.06), 0.1)

def test_unknown_grid_start_is_rejected() -> None:
  with pytest.raises(ValueError, match = 'Grid start not allowed'):
    bin_gray.range_of_numbers_binary_and_gray((0, 1), 0.1, grid_start = 'other')
