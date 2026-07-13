import numpy as np
from torch.optim import Optimizer


class WarmupScheduler:

    def __init__(
        self,
        optimizer,
        warmupSteps,
        totalSteps,
        warmupType = "linear",
        minLr = 1e-7,
    ):
        self.optimizer = optimizer
        self.warmupSteps = warmupSteps
        self.totalSteps = totalSteps
        self.warmupType = warmupType
        self.minLr = minLr
        self.currentStep = 0
        self.baseLr = optimizer.param_groups[0]["lr"]

    def step(self):
        self.currentStep += 1

        if self.currentStep <= self.warmupSteps:
            progress = self.currentStep / self.warmupSteps
            if self.warmupType == "linear":
                lrValue = self.baseLr * progress
            elif self.warmupType == "exponential":
                lrValue = self.baseLr * (progress ** 2)
            elif self.warmupType == "cosine":
                lrValue = self.baseLr * (
                    1 - np.cos(progress * np.pi / 2)
                )
            elif self.warmupType == "sqrt":
                lrValue = self.baseLr * np.sqrt(progress)
            else:
                lrValue = self.baseLr * progress
        else:
            decayProgress = (self.currentStep - self.warmupSteps) / (
                self.totalSteps - self.warmupSteps
            )
            lrValue = self.baseLr + (
                self.minLr - self.baseLr
            ) * decayProgress

        for paramGroup in self.optimizer.param_groups:
            paramGroup["lr"] = lrValue

    def getLastLr(self):
        return [
            paramGroup["lr"] for paramGroup in self.optimizer.param_groups
        ]
