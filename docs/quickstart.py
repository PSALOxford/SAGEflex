import sageflex

config = sageflex.load_config("conf/ippo_hems_smoke_2node.py")
result = sageflex.train(config)
sageflex.evaluate(result.run_dir)
