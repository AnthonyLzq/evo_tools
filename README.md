# Evo tools

This package has the goal to implement a general canonical [genetic algorithm](https://en.wikipedia.org/wiki/Genetic_algorithm).

## Requirements

- Python 3.10+
- pip

## Installation and usage

### Third-party library

If you want to use this package as a library, install it with pip:

```bash
pip install evo-tools
```

Then describe the problem with a [SymPy](https://www.sympy.org) expression and
run the algorithm:

```python
from evo_tools import Population
from sympy import symbols

x, y = symbols('x y')
population = Population(
  ranges = [(-5, 5), (-5, 5)],
  precision = 0.01,
  crossover_rate = 0.8,
  mutation_rate = 0.1,
  variables = 'x y',
  function = (x - 1) ** 2 + (y + 2) ** 2
)
scores, solution, result, fitness_avg = population.canonical_algorithm(
  MINIMIZE = True,
  RANDOM_SEED = 42
)

print(solution, result)
```

- `solution`: value of each variable for the best individual of the whole run.
- `result`: the objective evaluated at `solution`.
- `scores`: score of the best individual of each generation after the first one.
  Scores are relative to their own generation, so do not compare them with each
  other.
- `fitness_avg`: average objective value of each generation.

### Local development

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it:

```bash
source .venv/bin/activate
```

Install the package in editable mode:

```bash
python -m pip install --editable .
```

For day-to-day development with packaging and test tooling included:

```bash
python -m pip install --editable ".[dev]"
```

### Testing

Install the package with the test extra:

```bash
python -m pip install --editable ".[test]"
```

Run the full test suite directly with pytest:

```bash
python -m pytest -q
```

Run only the `bin_gray` helper tests with:

```bash
python -m pytest test/test_bin_gray.py -q
```

Run only the canonical algorithm tests with:

```bash
python -m pytest test/test_canonical_algorithm.py -q
```

## Canonical algorithm configuration

The canonical algorithm currently supports these parent selection methods:

- `fitness_proportionate`
- `roulette`
- `tournament`

These values are defined in `evo_tools.selection.PARENT_SELECTION_METHODS` and
re-exported from `evo_tools`, so library consumers can import the supported
options instead of relying on undocumented string literals.

```python
from evo_tools import PARENT_SELECTION_METHODS
```

It also exposes the supported crossover and mutation methods:

- `CROSSOVER_METHODS`: `one_point`, `two_points`, `uniform`
- `MUTATION_METHODS`: `one_point`, `two_points`, `flipping`

```python
from evo_tools import CROSSOVER_METHODS, MUTATION_METHODS
```

### Objective function

`function` must be a SymPy expression that only uses mathematical operations and
functions, or a number. Its symbols must be in `variables`, whose names must be
valid Python names, such as `x` or `x_1`.

Anything else raises a `ValueError` when the `Population` is created. For example,
text, dicts, Python functions, and undefined functions such as `Function('f')(x)`.
SymPy converts the expression to Python code to evaluate it. That code is checked
before it runs, and it can only have operations, your variables and functions of the
`math` module.

> [!WARNING]
> Never pass text that you do not trust to SymPy, such as the input of a web form.
> `sympify` and `parse_expr` execute it, and so do calls such as `sin(text)` or
> `expression.subs(x, text)`. This happens before `Population` can check anything.

### Ranges and precision

`precision` is the distance between two consecutive values of a variable. It must
be `1` or a number whose inverse is a multiple of 10, such as `0.1`, `0.05` or
`0.01`.

Values are always inside of the range. When the lower bound has more decimals than
`precision`, `grid_start` sets where the values start:

| `grid_start` | First value | Values of `(0.04, 1)` with precision `0.1` |
| --- | --- | --- |
| `'rounded'` (default) | First value of the range with as many decimals as `precision` | `0.1`, `0.2`, ..., `1.0` |
| `'exact'` | The lower bound | `0.04`, `0.14`, ..., `0.94` |

```python
from math import pi

population = Population(
  ranges = [(-pi, pi)],
  precision = 0.01,
  crossover_rate = 0.8,
  mutation_rate = 0.1,
  variables = 'x',
  function = x ** 2,
  grid_start = 'exact'
)
```

Use `'rounded'` if the solution may be a round number, such as `0` in this
example: with `'exact'`, the closest value to it is about `-0.0016`. Use `'exact'`
if the lower bound itself has to be a possible solution. The supported values are
in `evo_tools.GRID_STARTS`.

### Undefined objectives

Individuals whose objective is not a finite real number are discarded. This
happens, for example, with `1 / x` at 0 or `log(x)` for negative values.

If the objective is not defined for any individual of the initial population, the
run raises a `ValueError`. Check the ranges or increase `sample_size`.

### Reproducible runs

Pass `RANDOM_SEED` to get the same result every time you use the same arguments,
even on a `Population` that has already run:

```python
first_run = population.canonical_algorithm(RANDOM_SEED = 42)
second_run = population.canonical_algorithm(RANDOM_SEED = 42)

assert first_run == second_run
```

- The seed only affects its own run. Later runs without a seed stay random.
- A seeded run samples a new initial population. Without a seed, the same
  `Population` reuses the initial population of its previous run.
- `RANDOM_SEED` is not related to `SEED`, which sets how many pairs of parents
  are selected, as a fraction of the sample size.
- Results may change between NumPy versions.

### Early stopping

By default, a run can end before `ITERATIONS` when the best objective value stops
improving. Set `EARLY_STOPPING = False` to always run every iteration.

| Argument | Default | Description |
| --- | --- | --- |
| `EARLY_STOPPING` | `True` | Turns early stopping on or off. |
| `EARLY_STOPPING_MIN_ITERATIONS` | `10` | Iterations to run before stopping is allowed. |
| `EARLY_STOPPING_PATIENCE` | `10` | Iterations in a row without improvement needed to stop. |
| `EARLY_STOPPING_TOLERANCE` | `1e-6` | Smallest change that counts as an improvement. |
| `DIVERSITY_EARLY_STOPPING` | `False` | Also requires low diversity to stop. Needs `EARLY_STOPPING`. |
| `DIVERSITY_METRIC` | `'genotype_unique_ratio'` | Unique individuals divided by population size. It is the only metric. |
| `DIVERSITY_THRESHOLD` | `0.05` | Highest diversity, from `0` to `1`, that allows stopping. |

If your objective has very small values, lower `EARLY_STOPPING_TOLERANCE`.
Otherwise, real improvements may be ignored.

## Upgrading from 2.x

Version 3.0.0 has these incompatible changes:

- **Objective function:** it must be a SymPy expression. Strings raise a
  `ValueError`. You can convert the ones you wrote yourself with `sympy.sympify`,
  but never text that you do not trust. See [Objective function](#objective-function).
- **Solution values:** `solution` has `float` values instead of `str`.
- **Random seed:** `random.seed` and `numpy.random.seed` no longer affect the
  algorithm. Use `RANDOM_SEED`.
- **Early stopping:** the stop criterion changed, so the number of generations
  may be different. See [Early stopping](#early-stopping).
- **`range_of_numbers_binary_and_gray`:** it returns the full range by default
  instead of 80 random numbers. Pass `population_sample` to get fewer numbers,
  evenly spaced.
- **Private methods of `Population`:** they were removed. Their logic is now in
  separate modules.
- **Requirements:** Python 3.10 or later. `pandas` is no longer installed.
- **Console scripts:** `test_algorithm` and `test_bin_gray` were removed. Use
  `pytest`.
