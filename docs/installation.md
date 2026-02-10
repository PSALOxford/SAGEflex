# Installation

Installation requires `conda` to be installed. You can also
use `mamba` instead.

All commands should be run within a clone of the repository:

```shell
git clone https://github.com/PSALOxford/SAGEflex
cd SAGEflex
```

Create and activate the conda environment:
```shell
# if you are installing SAGEflex only
conda env create -f environment.yml
# if you want development addons, such as pytest and mkdocs-material
conda env create -f environment-dev.yml
# activate the environment
conda activate sageflex
```

## Docker

There is a supplied Dockerfile that you can use to run SAGEflex within
a containerised environment. This helps in reproducibility and portability.

Build and run the container:
```bash
docker-compose build
```

Then you can run scripts within the container:
```bash
docker-compose run --rm sageflex-gpu python powerflow/ieee13_powerflow.py
```

This command will:
- Build the Docker image (if not already built)
- Run the container with GPU support
- Execute the power flow test script
- Remove the container after execution

You can get an interactive shell, or run specific scripts in the container:

```shell
# Get interactive shell
docker-compose run --rm sageflex-gpu bash
# Run specific scripts
docker-compose run --rm sageflex-gpu python <script-name>
```

## Testing

To run tests, activate the conda environment, or within the container, run `pytest`