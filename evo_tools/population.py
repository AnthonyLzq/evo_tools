from sympy import exp, lambdify, sympify
from typing import Dict, List, Tuple, Union

from evo_tools.bin_gray import GRID_STARTS
from evo_tools.canonical import finalize_canonical_result, \
  run_canonical_algorithm, \
  validate_canonical_methods, \
  validate_early_stopping_parameters
from evo_tools.domain import build_sub_populations, validate_variable_count
from evo_tools.models import Individual, SubPopulation
from evo_tools.objective import validate_expression, \
  validate_objective_type, \
  validate_variable_names
from evo_tools.randomness import seeded_random_generator

# ParentSelectionMethods = Literal['fitness_proportionate', 'roulette', 'tournament']
# CrossoverMethods = Literal['one_point', 'two_points', 'uniform']
# MutationMethods = Literal['one_point', 'two_points', 'flipping']

class Population():
  """
  A class to represent a population
  --

  It is conformed by several PopulationMembers.

  Attributes
  --

  _sub_populations: List[:class:`SubPopulation`]
    A list of every SubPopulation from the Population, which is defined by
    the range.

  _precision: Union[float, int]
    A float or number value to decision how precise the ranges must but.

    If an int is passed, it must 1 and it will working with natural values
    in the range (or a least will try to).

    If a float is passed, it must be a decimal fraction, something lik 0.1, 0.01, etc.

  _crossover_rate: float
    Probability to crossover children.

  _mutation_rate: float
    Probability to mutate children.

  _variables_array: List[str]
    Parsed variable names used across the extracted canonical helpers.

  _parsed_function: exp
    Sympified objective function reused across initialization and evolution.

  _objective_function:
    Numeric callable compiled once for repeated per-individual evaluation.

  _print: bool = False
    Whether or not should print the output in the methods.

  _current_population: List[Individual]
    Population selected that will change in every iteration of the canonical
    algorithm.

  _initial_population: List[Individual]
    First population selected by the canonical algorithm.

  _best_individual: Individual
    Individual with the best objective value found during the whole run. It may
    not be part of the current population.
  """

  def __init__(
    self,
    ranges: List[Tuple[Union[float, int], Union[float, int]]],
    precision: Union[float, int],
    crossover_rate: float,
    mutation_rate: float,
    variables: str,
    function: exp,
    _print: bool = False,
    sample_size: int = 80,
    grid_start: str = GRID_STARTS[0]
  ) -> None:
    """
    Constructor to initialize a Population

    Args:
      ranges (List[Tuple[Union[float, int], Union[float, int]]])
        A list of the ranges that are going to be used to define the Population.
        It represents the domain of every variable in the equation to be
        minimized or maximized.

      precision (Union[float, int]):
        A decimal fraction (0.1, 0.01, etc.) or 1 if Natural numbers will be used.

      crossover_rate (float):
        A decimal value that indicates the probability of parents crossover.

      mutation_rate (float):
        A decimal value that indicates the probability of children mutation.

      variables (str):
        String with the variables separated by blanks. For example 'x y z'. Each
        one must be a valid Python name.

      function (exp):
        An expression created with sympy with the given variables, or a number.
        It can only have mathematical operations and functions.

      _print (bool, optional):
        Whether or not the output should be printed. Defaults to False.

      sample_size (int, optional):
        Number of individuals of the population. Defaults to 80.

      grid_start (str, optional):
        Where the values of each variable start: 'rounded' for the first value
        of the range with as many decimals as the precision, or 'exact' for its
        lower bound. Values are always inside of the range. Defaults to
        'rounded'.

    Raises:
      Exception: when there wasn't any range for the Population or the number of
      variables doesn't match the number of ranges.

      ValueError: when the name of a variable is not valid, or the function is not
      a mathematical expression of the given variables.
    """
    if len(ranges) == 0:
      raise Exception('At least one range is required')

    self._sub_populations: List[SubPopulation] = []
    self._precision = precision
    self._crossover_rate = crossover_rate
    self._mutation_rate = mutation_rate
    self._variables_array = variables.split()

    validate_objective_type(function)

    self._parsed_function = sympify(function, strict = True)
    self._print = _print
    self._current_population: List[Individual] = []
    self._initial_population: List[Individual] = []
    self._best_individual: Individual
    self._selection_strength: float = 0
    self._sample_size = sample_size

    self._sub_populations = build_sub_populations(
      ranges,
      self._precision,
      self._sample_size,
      grid_start
    )
    validate_variable_count(self._variables_array, self._sub_populations)
    validate_variable_names(self._variables_array)
    validate_expression(self._parsed_function, self._variables_array)

    # lambdify creates source code with the names and the expression, and executes
    # it. Both must be validated before this call.
    self._objective_function = lambdify(
      self._variables_array,
      self._parsed_function,
      modules = 'math'
    )

  def canonical_algorithm(
    self,
    ITERATIONS = 100,
    MINIMIZE = True,
    SEED = 1.1,
    PRINT = False,
    PARENT_SELECTION_METHOD = 'fitness_proportionate',
    CROSSOVER_METHOD = 'one_point',
    MUTATION_METHOD = 'one_point',
    RANDOM_SEED = None,
    EARLY_STOPPING = True,
    EARLY_STOPPING_MIN_ITERATIONS = 10,
    EARLY_STOPPING_PATIENCE = 10,
    EARLY_STOPPING_TOLERANCE = 1e-6,
    DIVERSITY_EARLY_STOPPING = False,
    DIVERSITY_METRIC = 'genotype_unique_ratio',
    DIVERSITY_THRESHOLD = 0.05
  ) -> Tuple[List[float], Dict[str, float], exp, List[float]]:
    """
    Canonical algorithm that follows the following steps:
    1. select initial population
    2. fitness the initial population
    3. select the best individual
    4. a loop:
      4.1. crossover
      4.2. selection
      4.3. stop early if the best objective stalled, else continue
    5. calculates the solution and return it

    Args:
      ITERATIONS (int, optional): number of iterations for the algorithm.
      Defaults to 100.
      MINIMIZE (bool, optional): a boolean that indicates if the problem
      is it a minimization or maximization problem. Defaults to True.
      SEED (float, optional): fraction of the sample size to fix the maximum
      number of parents. Defaults to 1.1.
      PRINT (bool, optional): a boolean that indicates if the output should be
      printed. Defaults to False.
      PARENT_SELECTION_METHOD (ParentSelectionMethods, optional): a method to
      select the parents. Defaults to 'fitness_proportionate'.
      CROSSOVER_METHOD (CrossoverMethods, optional): a method to
      crossover. Defaults to 'one_point'.
      MUTATION_METHOD (MutationMethods, optional): a method to mutate. Default
      to 'one_point'.
      RANDOM_SEED (int | None, optional): seed for this run only. The same seed
      and arguments always give the same result, because a seeded run samples a
      new initial population. Without a seed, the initial population of the
      previous run is reused. Defaults to None.
      EARLY_STOPPING (bool, optional): whether to stop when the best objective
      stops improving. Defaults to True.
      EARLY_STOPPING_MIN_ITERATIONS (int, optional): minimum number of
      iterations to run before early stopping is allowed. Defaults to 10.
      EARLY_STOPPING_PATIENCE (int, optional): number of stalled iterations to
      tolerate before stopping. Defaults to 10.
      EARLY_STOPPING_TOLERANCE (float, optional): minimum objective improvement
      required to reset patience. Defaults to 1e-6.
      DIVERSITY_EARLY_STOPPING (bool, optional): whether early stopping should
      also require low population diversity. Defaults to False.
      DIVERSITY_METRIC (str, optional): metric used for diversity-aware early
      stopping. Defaults to 'genotype_unique_ratio'.
      DIVERSITY_THRESHOLD (float, optional): maximum diversity ratio that allows
      diversity-aware early stopping. Defaults to 0.05.

    Raises:
      Exception: when a generation has a individual that is outside from all the
      given intervals.

      ValueError: when the objective is not defined for any individual of the
      initial population. Later individuals without a defined objective are
      discarded.

    Returns:
      Tuple[List[float], Dict[str, float], exp, fitness_avg_list]: A tuple that
      contains the list of historical scores from each generation, a Dict with
      the best solution found during the whole run for each given variable, the
      result calculated for that solution and the average of the fitness per
      each generation.
    """
    validate_canonical_methods(
      PARENT_SELECTION_METHOD,
      CROSSOVER_METHOD,
      MUTATION_METHOD
    )
    validate_early_stopping_parameters(
      EARLY_STOPPING,
      EARLY_STOPPING_MIN_ITERATIONS,
      EARLY_STOPPING_PATIENCE,
      EARLY_STOPPING_TOLERANCE,
      DIVERSITY_EARLY_STOPPING,
      DIVERSITY_METRIC,
      DIVERSITY_THRESHOLD
    )
    # A seeded run samples its own initial population, so its result depends only
    # on the arguments and not on what this object ran before.
    initial_population = [] if RANDOM_SEED is not None else self._initial_population

    with seeded_random_generator(RANDOM_SEED):
      self._initial_population, self._current_population, self._best_individual, \
        self._selection_strength, current_iteration, scores, fitness_avg_list = \
        run_canonical_algorithm(
          initial_population,
          self._sample_size,
          self._sub_populations,
          self._precision,
          self._parsed_function,
          self._variables_array,
          self._objective_function,
          MINIMIZE,
          ITERATIONS,
          SEED,
          PRINT,
          PARENT_SELECTION_METHOD,
          CROSSOVER_METHOD,
          MUTATION_METHOD,
          self._crossover_rate,
          self._mutation_rate,
          EARLY_STOPPING,
          EARLY_STOPPING_MIN_ITERATIONS,
          EARLY_STOPPING_PATIENCE,
          EARLY_STOPPING_TOLERANCE,
          DIVERSITY_EARLY_STOPPING,
          DIVERSITY_METRIC,
          DIVERSITY_THRESHOLD
        )

    solution, function = finalize_canonical_result(
      self._best_individual,
      self._parsed_function,
      self._variables_array,
      current_iteration,
      self._selection_strength,
      fitness_avg_list,
      PRINT
    )

    return scores, solution, function, fitness_avg_list
