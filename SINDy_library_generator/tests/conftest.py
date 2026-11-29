from pathlib import Path

import pytest
import torch

from sindy_prior.config import load_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def smoke_cfg():
    return load_config(ROOT / "configs" / "smoke.yaml")


@pytest.fixture(scope="session")
def data_cfg64(smoke_cfg):
    """Smoke data config with the v1 vocabulary degree (D0 = 3) and a short trajectory."""
    import copy

    c = copy.deepcopy(smoke_cfg.data)
    c.D0 = 3
    c.N = 32
    return c


DT = torch.float64
