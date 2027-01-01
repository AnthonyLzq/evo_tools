from time import time
from unicodedata import normalize
from sympy import Symbol, sympify, exp
from typing import Tuple, List, Dict

from evo_tools.objective import validate_variable_names
from evo_tools.population import Population

def generate_variables_and_equation() -> Tuple[str, str]:
  while True:
    variables = input('Welcome, please ingress your variables space separated (x y z ...): ')
    # Python normalizes the names that it reads, so sympify would not find them.
    variables = normalize('NFKC', variables)
    coefficients = input('- Please, ingress your coefficients space separated: ')
    exponents = input('- Please, ingress the exponent space separated for each variable: ')
    expected_result: float = float(input('- Please, ingress your expected result: '))

    variables_list = variables.split()
    # sympify executes text. The names are validated here, and the rest of the
    # equation only has numbers, which float checks below.
    validate_variable_names(variables_list)
    coefficients_list = coefficients.split()
    exponents_list = exponents.split()

    if len(variables_list) != len(coefficients_list):
      raise Exception('Variables size does not match the number of coefficients')

    if len(variables_list) != len(exponents_list):
      raise Exception('Variables size does not match the number of exponents')

    if exponents_list.__contains__(0):
      raise Exception('An exponent can not be zero')

    is_correct_input = '\n- Is this equation correct: f: '
    equation = ''

    for i, variable in enumerate(variables_list):
      current_coefficient = coefficients_list[i]
      current_exponent = exponents_list[i]

      if abs(float(current_coefficient)) != 1:
        if float(current_coefficient) > 0:
          if i != 0:
            equation += f' + {current_coefficient} * '
          else:
            equation += f'{current_coefficient} * '
        else:
          aux = current_coefficient.split('-')
          equation += f' {"- ".join(aux)} * '
      elif float(current_coefficient) == -1:
        equation += ' - '
      elif i != 0:
        equation += ' + '

      if float(current_exponent) != 1:
        equation += f'{variable}'
        equation += f'^{current_exponent}' \
          if float(current_exponent) > 0 else f'^({current_exponent})'
      else:
        equation += f'{variable}'

    equation += f' = {expected_result}'
    is_correct_input += f' {equation} [y/n]: '

    is_correct = input(f'{is_correct_input}')

    if ['y', 'Y'].__contains__(is_correct):
      break

  if float(expected_result) > 0:
    equation = equation.replace('=', '-')
  else:
    equation = equation.replace('=', '+')

  return variables, equation

def generate_precision_and_ranges(variables: str):
  ranges = []

  for variable in variables.split():
    lower_bound = float(
      input(f'\n- Please, ingress the lower bound for the range of {variable}: ')
    )
    upper_bound = float(
      input(f'- Please, ingress the upper bound for the range of {variable}: ')
    )

    if upper_bound < lower_bound:
      raise Exception('Bad range')

    ranges.append((lower_bound, upper_bound))

  precision = float(input('\n- Please, ingress the precision: '))

  if precision < 0 or precision > 1:
    raise Exception('Bad precision')

  return precision, ranges

def canonical_algorithm(
  crossover_rate = 1,
  mutation_rate = 0.3,
  sample_size = 80,
  iterations = 100,
  minimize = True,
  seed = 1.5,
  _print = False,
  parent_selection_method = 'fitness_proportionate',
  crossover_method = 'one_point',
  mutation_method = 'one_point',
  random_seed = None,
  early_stopping = True,
  early_stopping_min_iterations = 10,
  early_stopping_patience = 10,
  early_stopping_tolerance = 1e-6,
  diversity_early_stopping = False,
  diversity_metric = 'genotype_unique_ratio',
  diversity_threshold = 0.05
) -> Tuple[List[float], Dict[str, float], exp, List[float], float]:
  variables, equation = generate_variables_and_equation()
  precision, ranges = generate_precision_and_ranges(variables)
  population = Population(
    ranges,
    precision,
    crossover_rate,
    mutation_rate,
    variables = variables,
    function = sympify(
      equation,
      locals = {name: Symbol(name) for name in variables.split()}
    ),
    _print = False,
    sample_size = sample_size
  )

  if _print:
    print('\n#############################################')
    print('Running the canonical algorithm for: \n')
    print(f'Function: {equation}')
    print(f'Precision: {precision}')
    print(f'Ranges: {ranges}')
    print('\n#############################################')

  start = time()
  scores, solution, result, fitness_avg = population.canonical_algorithm(
    ITERATIONS = iterations,
    MINIMIZE = minimize,
    SEED = seed,
    PRINT = _print,
    PARENT_SELECTION_METHOD = parent_selection_method,
    CROSSOVER_METHOD = crossover_method,
    MUTATION_METHOD = mutation_method,
    RANDOM_SEED = random_seed,
    EARLY_STOPPING = early_stopping,
    EARLY_STOPPING_MIN_ITERATIONS = early_stopping_min_iterations,
    EARLY_STOPPING_PATIENCE = early_stopping_patience,
    EARLY_STOPPING_TOLERANCE = early_stopping_tolerance,
    DIVERSITY_EARLY_STOPPING = diversity_early_stopping,
    DIVERSITY_METRIC = diversity_metric,
    DIVERSITY_THRESHOLD = diversity_threshold
  )
  end = time()
  spend_time = end - start

  if _print:
    print()
    print('scores      :', scores)
    print('solution    :', solution)
    print('result      :', result)
    print(f'time elapsed: {end - start}s')

  return scores, solution, result, fitness_avg, spend_time
