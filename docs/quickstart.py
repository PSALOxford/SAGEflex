import sageflex

config = sageflex.load_config("conf/ippo_hems_smoke_2node.py")
sageflex.train(config)
