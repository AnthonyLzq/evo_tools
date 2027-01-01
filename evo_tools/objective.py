from keyword import iskeyword
from numbers import Number
from typing import Any, List

from sympy import Basic, Symbol, preorder_traversal
from sympy.core.function import AppliedUndef
from sympy.core.symbol import Str

# SymPy modules with the operations and functions that an objective can use. Other
# modules, such as sympy.codegen.ast, can represent code.
MATHEMATICAL_MODULES = (
  'sympy.codegen.cfunctions',
  'sympy.concrete',
  'sympy.core',
  'sympy.functions',
  'sympy.logic'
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

def _is_mathematical(node: Any) -> bool:
  # Str is plain text, and AppliedUndef is a function without a definition or with
  # a Python function as its definition.
  if isinstance(node, (AppliedUndef, Str)):
    return False

  module = type(node).__module__ or ''

  return any(
    module == allowed_module or module.startswith(f'{allowed_module}.')
    for allowed_module in MATHEMATICAL_MODULES
  )

def validate_expression(expression: Basic, variables_array: List[str]) -> None:
  """
  Function to check that an expression only has mathematical operations and
  functions of the given variables. SymPy creates source code with the expression
  and executes it, so anything else could execute other code.

  Args:
    expression (Basic):
      SymPy expression to check.

    variables_array (List[str]):
      Names of the variables.

  Raises:
    ValueError: when a part of the expression is not mathematical, or when it has
    a symbol that is not one of the variables.
  """
  for node in preorder_traversal(expression):
    if not _is_mathematical(node):
      raise ValueError(
        f'{type(node).__name__} is not a mathematical function supported in the '
        'objective function'
      )

    # It includes the symbols that are not variables, such as the index of a sum.
    if isinstance(node, Symbol):
      validate_variable_names([node.name])

  unknown_symbols = {str(symbol) for symbol in expression.free_symbols}
  unknown_symbols.difference_update(variables_array)

  if unknown_symbols:
    names = ', '.join(repr(name) for name in sorted(unknown_symbols))

    raise ValueError(
      f'The objective function has symbols that are not in variables: {names}'
    )
