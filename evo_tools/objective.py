import ast
import math
from keyword import iskeyword
from numbers import Number
from typing import Any, Callable, Dict, List, Set

from sympy import Basic, Dummy, Idx, Symbol, lambdify, preorder_traversal
from sympy.core.function import AppliedUndef
from sympy.printing.pycode import PythonCodePrinter

# Everything that the code of an objective can have. SymPy writes sums as
# builtins.sum(... for i in range(...)).
ALLOWED_MODULES = frozenset(['builtins', 'math'])
ALLOWED_FUNCTIONS = frozenset(['abs', 'max', 'min', 'range', 'sum']).union(
  name for name in dir(math) if not name.startswith('_')
)
ALLOWED_SYNTAX = (
  ast.Attribute,
  ast.BinOp,
  ast.BoolOp,
  ast.Call,
  ast.Compare,
  ast.Constant,
  ast.Expression,
  ast.GeneratorExp,
  ast.IfExp,
  ast.Name,
  ast.UnaryOp,
  ast.boolop,
  ast.cmpop,
  ast.comprehension,
  ast.expr_context,
  ast.operator,
  ast.unaryop
)

def validate_variable_names(names: List[str]) -> None:
  """
  Function to check that every name can only be the name of a variable. SymPy
  creates source code with the names, so any other text could be executed.

  Args:
    names (List[str]):
      Names to check.

  Raises:
    ValueError: when a name is not a valid Python name.
  """
  for name in names:
    if not name.isidentifier() or iskeyword(name):
      raise ValueError(
        f'{name!r} is not a valid variable name. Use letters, numbers and '
        'underscores, without a number at the start or Python keywords'
      )

def validate_objective_type(function: Any) -> None:
  """
  Function to check the type of an objective before SymPy converts it, because
  SymPy executes the strings that it finds, also inside of a dict or a tuple.

  Args:
    function (Any):
      Objective given by the user.

  Raises:
    ValueError: when the objective is not a SymPy expression or a number.
  """
  if not isinstance(function, (Basic, Number)):
    raise ValueError(
      'Function must be a SymPy expression or a number, not '
      f'{type(function).__name__}'
    )

def _reject(part: str) -> None:
  raise ValueError(
    'The objective function can only have mathematical operations and functions. '
    f'This is not supported: {part}'
  )

def _validate_code(code: str, names: Set[str]) -> None:
  """
  Function to check that the source code of an objective only calculates a number.

  Args:
    code (str):
      Python expression to check. It is not executed.

    names (Set[str]):
      Names of the variables and of the indexes of sums.

  Raises:
    ValueError: when the code has something that is not in ALLOWED_SYNTAX, or uses
    a name that is not in names, ALLOWED_FUNCTIONS or ALLOWED_MODULES.
  """
  try:
    nodes = list(ast.walk(ast.parse(code, mode = 'eval')))
  except SyntaxError:
    _reject(repr(code))

  # Python normalizes the names of the code, so these must be normalized too.
  assignable_names = {ast.parse(name, mode = 'eval').body.id for name in names}
  readable_names = assignable_names | ALLOWED_FUNCTIONS | ALLOWED_MODULES

  for node in nodes:
    if not isinstance(node, ALLOWED_SYNTAX):
      _reject(type(node).__name__)

    if isinstance(node, ast.Name) and node.id not in (
      readable_names if isinstance(node.ctx, ast.Load) else assignable_names
    ):
      _reject(repr(node.id))

    if isinstance(node, ast.Attribute) and not (
      isinstance(node.ctx, ast.Load)
      and isinstance(node.value, ast.Name)
      and node.value.id in ALLOWED_MODULES
      and node.attr in ALLOWED_FUNCTIONS
    ):
      _reject(repr(node.attr))

class _ObjectivePrinter(PythonCodePrinter):
  """
  Printer that lambdify uses to convert an objective to source code. It only writes
  the names of the variables, which are already validated, and checks the code
  before lambdify executes it.
  """
  def __init__(self, variables_array: List[str]) -> None:
    # The same settings that lambdify uses for the math module.
    super().__init__({
      'fully_qualified_modules': False,
      'inline': True,
      'allow_unknown_functions': True,
      'user_functions': {}
    })
    self._variables = set(variables_array)
    self._indexes: Dict[Symbol, str] = {}

  def _print_Symbol(self, expr: Symbol) -> str:
    # The name of a Dummy is not unique, so it is never the name of a variable.
    if expr.name in self._variables and not isinstance(expr, Dummy):
      return expr.name

    # Other symbols, such as the index of a sum, can have any text as their name.
    # It is replaced, so that the text is never part of the code.
    if expr not in self._indexes:
      name = f'index_{len(self._indexes)}'

      while name in self._variables:
        name += '_'

      self._indexes[expr] = name

    return self._indexes[expr]

  _print_Dummy = _print_Symbol

  def _print_Idx(self, expr: Idx) -> str:
    return self._print(expr.label)

  def doprint(self, expr: Any, assign_to: Any = None) -> str:
    try:
      code = super().doprint(expr, assign_to)
    except NotImplementedError:
      _reject(str(expr))

    _validate_code(code, self._variables.union(self._indexes.values()))

    return code

def compile_objective(
  expression: Basic,
  variables_array: List[str]
) -> Callable[..., Any]:
  """
  Function to convert a SymPy expression to a Python function, which is faster to
  evaluate. SymPy does it by creating source code and executing it, so the
  expression and the code are checked first.

  Args:
    expression (Basic):
      SymPy expression to convert.

    variables_array (List[str]):
      Names of the variables, in the order of the arguments of the function.

  Raises:
    ValueError: when the name of a variable is not valid, or the expression has
    symbols that are not variables or anything that is not mathematical.

  Returns:
    Callable[..., Any]: the function.
  """
  validate_variable_names(variables_array)

  for node in preorder_traversal(expression):
    # A function without a definition can have any name, also the one of a function
    # of Python, and any Python function as its implementation.
    if not isinstance(node, Basic) or isinstance(node, AppliedUndef):
      _reject(str(node))

  unknown_symbols = {str(symbol) for symbol in expression.free_symbols}
  unknown_symbols.difference_update(variables_array)

  if unknown_symbols:
    names = ', '.join(repr(name) for name in sorted(unknown_symbols))

    raise ValueError(
      f'The objective function has symbols that are not in variables: {names}'
    )

  return lambdify(
    variables_array,
    expression,
    modules = 'math',
    printer = _ObjectivePrinter(variables_array)
  )
