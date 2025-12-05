# SAGEflex registry of environments
# Future resources (like incoming data streams) should also be registered here
# with their own register_<resource>() function

ENVS = {}


def register_env(name: str):
    def decorator(cls):
        print("Registering environment:", name)
        ENVS[name] = cls
        return cls

    return decorator


def make_env(config: dict):
    if "ENV_NAME" not in config:
        raise KeyError("Configuration missing ENV_NAME")
    name = config["ENV_NAME"]
    if name not in ENVS:
        raise KeyError(
            f"Environment {name!r} not registered, use sageflex.registry.register_env() as a decorator"
        )
    env_cls = ENVS[name]
    if "make_network" not in dir(env_cls):
        raise NotImplementedError(
            "Not a valid SAGEflex environment, must have make_network() implemented"
        )
    return env_cls(**config["ENV_KWARGS"])
