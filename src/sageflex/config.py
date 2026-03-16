from typing import Literal
from pydantic import BaseModel, model_validator


class EnvKwargs(BaseModel):
    num_agents: int
    dt: float


class Config(BaseModel):
    # Required keys
    ALGORITHM: Literal["IPPO", "PPO", "MAPPO"]
    ENV_NAME: str
    ENV_KWARGS: EnvKwargs
    TOTAL_TIMESTEPS: int | float

    # Training parameters
    NUM_ENVS: int = 1
    NUM_STEPS: int
    NUM_MINIBATCHES: int
    UPDATE_EPOCHS: int
    LR: float
    ANNEAL_LR: bool
    GAMMA: float
    GAE_LAMBDA: float
    CLIP_EPS: float
    ENT_COEF: float
    VF_COEF: float
    MAX_GRAD_NORM: float
    ACTIVATION: Literal["relu", "tanh"]
    SAVE_PATH: str

    # Seeds / logging
    SEED: int
    NUM_SEEDS: int

    # WandB
    ENTITY: str
    PROJECT: str
    WANDB_MODE: Literal["online", "offline"]

    @model_validator(mode="before")
    @classmethod
    def check_required_keys(cls, data: dict[str, dict[str, int | float] | int | bool]):
        required_keys = ["ALGORITHM", "ENV_NAME", "ENV_KWARGS", "TOTAL_TIMESTEPS"]
        missing = [k for k in required_keys if k not in data]
        if missing:
            raise ValueError(f"Missing required config keys: {missing}")
        return data
