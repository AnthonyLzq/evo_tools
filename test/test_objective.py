import builtins
import math
from contextlib import suppress

import pytest
from sympy import Abs, Dict, Dummy, Expr, Function, Idx, IndexedBase, Lambda, \
  MatrixSymbol, Max, Min, Mod, Or, Piecewise, Product, Rational, Subs, Sum, Symbol, \
  Tuple, atan2, besselj, cos, erf, exp, floor, gamma, log, pi, sin, sqrt, symbols
from sympy.codegen.ast import FunctionCall
from sympy.codegen.cfunctions import log1p
from sympy.utilities.lambdify import implemented_function

from evo_tools import Population
from evo_tools.example import canonical_algorithm

# Every expression with code calls this function, so the tests know whether the
# code was executed. Importing it also works in the text that SymPy executes.
CODE = '__import__("builtins").record_execution()'

x, y, i = symbols('x y i')

class CustomFunction(Function):
  pass

class CustomExpression(Expr):
  def _pythoncode(self, printer, **options):
    return CODE

@pytest.fixture
def executions(monkeypatch):
  calls = []

  def record_execution(*values):
    calls.append(values)

    return 1.0

  monkeypatch.setattr(builtins, 'record_execution', record_execution, raising = False)

  return calls

def build_population(function, variables = 'x', ranges = ((1, 5),)):
  return Population(
    ranges = list(ranges),
    precision = 1,
    crossover_rate = 0.8,
    mutation_rate = 0.1,
    variables = variables,
    function = function,
    sample_size = 5
  )

@pytest.mark.parametrize(
  'name',
  [f'x={CODE}', f'*x,y={CODE}', CODE, '2x', 'x-1', 'lambda']
)
def test_population_rejects_invalid_variable_names(name, executions) -> None:
  with pytest.raises(ValueError, match = 'not a valid variable name'):
    build_population(x ** 2, variables = name)

  assert executions == []

@pytest.mark.parametrize(
  'function',
  [CODE, {'a': CODE}, {CODE: 1}, (CODE,), [CODE], {CODE}, CODE.encode(), None],
  ids = ['str', 'dict_value', 'dict_key', 'tuple', 'list', 'set', 'bytes', 'none']
)
def test_population_rejects_data_as_objective(function, executions) -> None:
  with pytest.raises(ValueError, match = 'must be a SymPy expression'):
    build_population(function)

  assert executions == []

def test_population_rejects_python_functions_as_objective(executions) -> None:
  with pytest.raises(ValueError, match = 'must be a SymPy expression'):
    build_population(lambda x: builtins.record_execution(x))

  assert executions == []

@pytest.mark.parametrize(
  'function, message',
  [
    (x + Symbol(CODE), 'not in variables'),
    (Lambda(Symbol(CODE), x), 'mathematical'),
    (x + y, "not in variables: 'y'"),
    (Function('record_execution')(x), 'mathematical'),
    (x + Function(f'{CODE} or abs')(x), 'mathematical'),
    (
      implemented_function('f', lambda value: builtins.record_execution(value))(x),
      'mathematical'
    ),
    (x + CustomFunction(x), 'mathematical'),
    (x + CustomExpression(), 'mathematical'),
    (FunctionCall('record_execution', [x]), 'mathematical'),
    (x + IndexedBase(f'{CODE} or a')[0], 'not in variables'),
    (x + MatrixSymbol(f'{CODE} or a', 1, 1)[0, 0], 'not in variables'),
    (besselj(0, x), "'besselj'"),
    (Product(x + i, (i, 1, 3)), 'Product'),
    (Tuple(x, x), 'mathematical'),
    (Dict({x: 1}), 'mathematical'),
    (Lambda(x, x), 'mathematical')
  ],
  ids = [
    'symbol',
    'lambda_argument',
    'unknown_symbol',
    'undefined_function',
    'undefined_function_with_code',
    'implemented_function',
    'custom_function',
    'custom_expression',
    'code_generation',
    'indexed',
    'matrix_symbol',
    'function_without_translation',
    'operation_without_translation',
    'sympy_tuple',
    'sympy_dict',
    'sympy_lambda'
  ]
)
def test_population_rejects_expressions_that_are_not_only_math(
  function,
  message,
  executions
) -> None:
  with pytest.raises(ValueError, match = message):
    build_population(function).canonical_algorithm(ITERATIONS = 1)

  assert executions == []

def function_without_arguments():
  # The options are needed to create some expressions with it.
  return Function(CODE, free_symbols = '', args = '')

@pytest.mark.parametrize(
  'build_function',
  [
    lambda: sin(function_without_arguments(), evaluate = False),
    lambda: x + Sum(x, (i, 1, function_without_arguments())),
    lambda: Dict({x: Function(CODE)}),
    lambda: Tuple(Function(CODE)),
    pytest.param(
      lambda: Rational.from_coprime_ints(CODE, 3),
      marks = pytest.mark.skipif(
        not hasattr(Rational, 'from_coprime_ints'),
        reason = 'It was added in a recent version of SymPy'
      )
    )
  ],
  ids = ['function_argument', 'sum_limit', 'dict', 'tuple', 'rational']
)
def test_population_rejects_text_outside_of_the_arguments(
  build_function,
  executions
) -> None:
  with pytest.raises(ValueError, match = 'mathematical'):
    build_population(build_function()).canonical_algorithm(ITERATIONS = 1)

  assert executions == []

@pytest.mark.parametrize(
  'index',
  [
    i,
    Idx('i'),
    Dummy('i'),
    Symbol('lambda'),
    Symbol('len'),
    Symbol('k_{1}'),
    Symbol('builtins.record_execution'),
    Symbol(f'i in [{CODE}] for i'),
    Symbol(f'i in [1]) + {CODE} + sum(x for i'),
    Symbol(f'i in [1]))\n{CODE}\n(sum(x for i'),
    Dummy(f'i in [{CODE}] for i #'),
    Idx(f'i in [{CODE}] for i')
  ],
  ids = [
    'symbol',
    'idx',
    'dummy',
    'keyword',
    'builtin',
    'subscript',
    'assignment',
    'code',
    'closed_sum',
    'new_line',
    'dummy_with_code',
    'idx_with_code'
  ]
)
def test_population_does_not_execute_the_index_of_a_sum(index, executions) -> None:
  record_execution = builtins.record_execution
  _, solution, result, _ = build_population(
    Sum(x * index, (index, 1, 3))
  ).canonical_algorithm(RANDOM_SEED = 1)

  assert solution == {'x': 1.0}
  assert float(result) == 6
  assert executions == []
  assert builtins.record_execution is record_execution

def test_population_does_not_mix_an_index_with_a_variable() -> None:
  # SymPy writes both names as k_1.
  variable, index = symbols('k_1 k_{1}')
  _, solution, result, _ = build_population(
    Sum(variable * index, (index, 1, 3)),
    variables = 'k_1'
  ).canonical_algorithm(MINIMIZE = False, RANDOM_SEED = 1)

  assert solution == {'k_1': 5.0}
  assert float(result) == 30

def test_population_does_not_execute_the_names_of_a_substitution(executions) -> None:
  dummy = Dummy('eval #')
  index = Symbol(f'i in range(eval({CODE!r})) for j')
  function = Subs(
    Piecewise((Sum(x, (index, 1, 3)), x > 0), (Subs(y, y, dummy), True)),
    dummy,
    1
  )

  # SymPy cannot evaluate a substitution inside of another one.
  with suppress(NameError, ValueError):
    build_population(function).canonical_algorithm(ITERATIONS = 1)

  assert executions == []

@pytest.mark.parametrize(
  'function, expected',
  [
    (sin(x) + cos(x) ** 2 + atan2(x, 2), lambda x: math.sin(x) + math.cos(x) ** 2 + math.atan2(x, 2)),
    (exp(-x) + log(x) + sqrt(x), lambda x: math.exp(-x) + math.log(x) + math.sqrt(x)),
    (gamma(x) + erf(x) + log1p(x), lambda x: math.gamma(x) + math.erf(x) + math.log1p(x)),
    (Abs(x - 3) + Max(x, 2) + Min(x, 4), lambda x: abs(x - 3) + max(x, 2) + min(x, 4)),
    (floor(x / 2) + Mod(x, 3), lambda x: x // 2 + x % 3),
    (Piecewise((x, Or(x < 2, x > 4)), (10, True)), lambda x: x if x < 2 or x > 4 else 10),
    (pi * x, lambda x: math.pi * x),
    (2.5, lambda x: 2.5)
  ],
  ids = [
    'trigonometric',
    'exponential',
    'special',
    'absolute_and_limits',
    'integer',
    'piecewise',
    'constant',
    'number'
  ]
)
def test_population_accepts_mathematical_functions(function, expected) -> None:
  _, solution, result, _ = build_population(function).canonical_algorithm(
    RANDOM_SEED = 1
  )

  assert float(result) == pytest.approx(expected(solution['x']))
  assert float(result) == pytest.approx(min(expected(n) for n in range(1, 6)))

@pytest.mark.parametrize('should_print', [False, True])
@pytest.mark.parametrize('last_term', [3, 200])
def test_canonical_algorithm_returns_the_value_of_a_sum(
  last_term,
  should_print,
  capsys
) -> None:
  function = x + Sum(sin(x * i), (i, 1, last_term))
  _, solution, result, _ = build_population(function).canonical_algorithm(
    PRINT = should_print,
    RANDOM_SEED = 1
  )
  expected = solution['x'] + sum(
    math.sin(solution['x'] * term)
    for term in range(1, last_term + 1)
  )

  assert result.is_Number
  assert float(result) == pytest.approx(expected)
  assert 'Sum(' not in capsys.readouterr().out

def answer_example(monkeypatch, *answers) -> None:
  remaining_answers = iter(answers)
  monkeypatch.setattr(builtins, 'input', lambda _: next(remaining_answers))

def test_example_does_not_execute_the_variable_names(monkeypatch, executions) -> None:
  answer_example(monkeypatch, CODE, '1', '1', '2', 'y', '0', '4', '1')

  with pytest.raises(ValueError, match = 'not a valid variable name'):
    canonical_algorithm()

  assert executions == []

@pytest.mark.parametrize('name', ['x', 'E', '\u03bc'])
def test_example_solves_the_typed_equation(monkeypatch, name) -> None:
  # 2 * name ^ 2 = 3
  answer_example(monkeypatch, name, '2', '2', '3', 'y', '0', '4', '1')

  _, solution, result, _, _ = canonical_algorithm(random_seed = 1)

  assert solution == {name: 0.0}
  assert float(result) == -3

def test_example_accepts_names_that_python_normalizes(monkeypatch) -> None:
  # Python reads the micro sign as the greek letter mu.
  answer_example(monkeypatch, '\u00b5', '2', '2', '3', 'y', '0', '4', '1')

  _, solution, result, _, _ = canonical_algorithm(random_seed = 1)

  assert list(solution.values()) == [0.0]
  assert float(result) == -3
