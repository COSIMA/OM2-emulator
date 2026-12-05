# Instructions for coding agents

Read the [contributor's guide](docs/src/contributing.md) first: its rules (the coupler is ACCESS-OM2's physics, no
opt-in flags in `src/`, notebooks written to be read, ...) apply to agents as much as to people.

## Docstrings

The [API page](https://cosima.github.io/OM2-emulator/appendix/library.html) is built from the docstrings in `src/`,
so they are the reference documentation of the code.

- **Every public module, class, function and method has one** (public: no leading underscore). Say what it does,
  the shapes and units of its inputs and outputs, and anything a caller could get wrong. A method whose behaviour
  the class docstring already gives (`forward(z) -> ...`) may go without.
- **Plain text, not reStructuredText, Markdown, or Google/NumPy sections.** On the API page:
  - a paragraph at the docstring's own indentation is shown as prose, its lines joined (reflowed);
  - lines indented further (aligned tables of arguments, formulas) are shown exactly as written, in a code block;
  - `name` in single backticks is shown as inline code. Nothing else is interpreted.
- **Lines at most 120 characters** (most are ~115), and never break a line inside a name (`fit_` then
  `normalisation`).
- **Shapes as (B, C, H, W), units in parentheses** ((K), W/m2, kg m^-2 s^-1), signs stated (> 0 into the ocean).
  Units and shapes are plain text, not code. Powers are written with `^` or as a trailing digit after a slash
  (m^-2, R^2, kg/m2): the API page shows them as superscripts (m⁻², R², kg/m²).
- **Code in prose goes in single backticks**, never reStructuredText's double backticks: names of arguments,
  variables, constants, functions, classes, modules and files (`tau_x`, `LAST_RERUN_YEAR`, `RerunYear`,
  `coupler.open_ocean_fluxes`, `native_train.py`, `run_dir/config.json`), and expressions (`u(i, j)`,
  `read(key, steps)`, `(i-1, j)`). Lines indented further are shown as code already: no backticks there.
- **Physics checked against ACCESS-OM2 offline records the check in the docstring** (what was compared, the R² or
  the error).

An example:

```python
def physical_steps(rerun, steps, ocean_cells, pool=None):
    """
    The state, the fluxes and the ice of consecutive steps of a RerunYear (step -1: the start of the year), at the
    ocean cells:
        state   (n, 6, N) float64  STATE at the end of each step (J/m2, psu kg/m2, degC, psu, m/s, m/s)
        fluxes  (n, 5, N) float64  FLUXES applied in each step: heat, freshwater, tau_x, tau_y, salt
        aice    (n, N)
    """
```

`python docs/check_docstrings.py src` checks the formatting (long lines, names split over a line, double backticks,
tabs) and lists public names with no docstring; the docs workflow runs it on every pull request and fails on a
formatting problem.
