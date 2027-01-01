from typing import List, Sequence
from functools import reduce

from sympy import exp

def sub_strings_by_array(s: str, l: Sequence[int]) -> List[str]:
  """
  Function to split a string based in a list of sizes.
  For example, consider the following str: '101101101110'
  and the following list: [2, 3, 5, 2]. Then the output will be:
  ['10', '110', '11011', '10'].

  Args:
    s (str):
      String to be splitted

    a (List[int]):
      List of sizes to split the str.

  Raises:
    Exception: if the length of the str is different from the sum of values
    from the list.

  Returns:
    List[str]:
      The splitted str.
  """
  sub_strings: List[str] = []
  i = 0
  length = reduce(lambda a, b: a + b, l)

  if (length != len(s)):
    raise Exception(
      'The sum of the values in the array must be the same length of the array'
    )

  while (len(s) > 0 and i < len(l)):
    current_sub_string = s[:l[i]]
    sub_strings.append(current_sub_string)
    s = s[l[i]:]
    i += 1

  return sub_strings

def evaluate_function(
  function: exp,
  variables_array: Sequence[str],
  values: Sequence[float]
) -> exp:
  """
  Function to replace every variable of a SymPy expression with its value.

  Variables are matched by name against the symbols of the expression. Passing
  the name to subs would create a symbol without assumptions, which is not equal
  to one such as symbols('x', real = True), so nothing would be replaced.

  Args:
    function (exp):
      SymPy expression to evaluate.

    variables_array (Sequence[str]):
      Names of the variables.

    values (Sequence[float]):
      Value of each variable, in the same order as the names.

  Returns:
    exp: the expression with the variables replaced.
  """
  for variable, value in zip(variables_array, values):
    for symbol in function.free_symbols:
      if str(symbol) == variable:
        function = function.subs(symbol, value)

  return function
