def register_custom_envs():
    """
    A function to dynamically register custom environments with JAX MARL.
    """
    print("--- Registering custom JAX MARL environments ---")

    # 1. Import JAX MARL's registration module
    # We need to access its registry list and the original make function.
    from jaxmarl import registration
    from jaxmarl import make as original_make

    # 2. Define the ID and path for your custom environments.
    # The format is "env_id": "full.import.path.to.module:ClassName".
    # This path should be relative to your project root.
    # For example, let's assume your environment is in ./environments/hems.py
    # and the class is named SimpleHEMS.
    custom_envs = {
        "SimpleHEMS-d-v0": "sageflex_environments.hems_d:SimpleHEMS_d" ,
        "SimpleHEMS-c-v0": "sageflex_environments.hems_c:SimpleHEMS_c",
        "SimpleHEMS-Network-v0": "sageflex_environments.hems_c_network:SimpleHEMS_Network",
    }

    # 3. Create a new, wrapped `make` function.
    def custom_make(env_id: str, **env_kwargs):
        # If the requested ID is one of our custom environments...
        if env_id in custom_envs:
            # ...dynamically import it.
            import importlib
            module_path, class_name = custom_envs[env_id].split(':')
            module = importlib.import_module(module_path)
            env_class = getattr(module, class_name)
            return env_class(**env_kwargs)
        
        # Otherwise, fall back to the original `make` function.
        return original_make(env_id, **env_kwargs)

    # 4. Replace JAX MARL's original `make` function with our new one (monkey patching!).
    registration.make = custom_make
    # To also patch the top-level `jaxmarl.make`, we modify it directly.
    import jaxmarl
    jaxmarl.make = custom_make

    # 5. Add our custom environment ID to the registered list to pass any pre-checks.
    for env_id in custom_envs.keys():
        if env_id not in registration.registered_envs:
            registration.registered_envs.append(env_id)
            
    print(f"--- Successfully registered: {list(custom_envs.keys())} ---")

# Execute the registration function immediately when this file is imported.
register_custom_envs()