run the following commands:

```
conda env create -f environment.yml
conda activate sageflex
```

**To install E-PyMARL for benchmarking**\
Here I recommend to install a seperate environment
```
conda create -n epymarl python=3.10 -y
conda activate epymarl

# install torch first
pip install torch --index-url https://download.pytorch.org/whl/cu121
# or CPU: pip install torch --index-url https://download.pytorch.org/whl/cpu

# then dependencies for epymarl
cd benchmark_EPyMARL
pip install -r requirements.txt
pip install -r env_requirements.txt
```
