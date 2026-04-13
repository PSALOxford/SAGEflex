**To install E-PyMARL for benchmarking**\
Here I recommend to install a seperate environment
```
conda create -n epymarl python=3.10 -y
conda activate epymarl

git clone https://github.com/uoe-agents/epymarl
cd epymarl
pip install -r requirements.txt
pip install -r env_requirements.txt
pip install wandb
```
