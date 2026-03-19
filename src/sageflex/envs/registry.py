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


def deprecated(name: str):
    def decorator(cls):
        print(f"WARNING: Environment {name} is deprecated and should not be used.")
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
    return env_cls(**config["ENV_KWARGS"])


