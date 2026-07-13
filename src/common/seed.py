import random

import numpy as np


def SeedPolicy(
    seed,
    deterministicCudnn = False,
    benchmarkCudnn = True,
):

    return dict(
        seed=seed,
        deterministicCudnn=deterministicCudnn,
        benchmarkCudnn=benchmarkCudnn,
    )


def setGlobalSeed(policy):

    random.seed(policy["seed"])
    np.random.seed(policy["seed"])

    try:
        import torch
    except ModuleNotFoundError:
        return

    torch.manual_seed(policy["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(policy["seed"])
        torch.backends.cudnn.deterministic = policy["deterministicCudnn"]
        torch.backends.cudnn.benchmark = policy["benchmarkCudnn"]


def setSeed(
    seed,
    *,
    deterministicCudnn = False,
    benchmarkCudnn = True,
):
    setGlobalSeed(
        SeedPolicy(
            seed,
            deterministicCudnn=deterministicCudnn,
            benchmarkCudnn=benchmarkCudnn,
        )
    )
