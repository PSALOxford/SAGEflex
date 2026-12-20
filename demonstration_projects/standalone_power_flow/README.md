# AC power flow and demand sensitivities

Study the effect of scaling active and reactive demand together. The default
cases are IEEE13 and case14. Edit the network names and multipliers in
`conf/cases.py`. Both networks ship with SAGEflex.

Keep the local `.sageflex/` dependency with the project. From this directory run

```sh
uv sync --locked
uv run python -m scripts.solve
uv run --locked --extra notebooks jupyter lab visualisation/plot.ipynb
```

The solver writes `results/tables/supply.csv`. Check convergence for each
scenario before interpreting its derivative. The sensitivity is the change in
supply in kW per unit change in the demand multiplier. The plotting notebook
saves the response curves under `results/figures/`.
