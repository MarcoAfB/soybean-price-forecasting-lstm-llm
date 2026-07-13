from collections.abc import Sequence

import torch
from torch import Tensor, nn


class StackedLSTM(nn.Module):

    def __init__(
        self,
        inputSize = 1,
        hiddenLayerSizes = (128, 64),
        numLayersPerBlock = 1,
        dropoutRate = 0.2,
        bidirectional = True,
    ):
        super().__init__()

        self.bidirectional = bidirectional

        self.lstmLayers = nn.ModuleList()
        self.dropoutLayers = nn.ModuleList()

        currentInputSize = inputSize

        for hiddenSize in hiddenLayerSizes:
            self.lstmLayers.append(
                nn.LSTM(
                    currentInputSize,
                    hiddenSize,
                    num_layers=numLayersPerBlock,
                    batch_first=True,
                    dropout=0 if numLayersPerBlock == 1 else dropoutRate,
                    bidirectional=bidirectional,
                )
            )
            self.dropoutLayers.append(nn.Dropout(dropoutRate))
            currentInputSize = hiddenSize * (2 if bidirectional else 1)

        self.finalDropout = nn.Dropout(dropoutRate)
        self.outputLayer = nn.Linear(currentInputSize, 1)

    def forward(self, inputs):
        for lstmLayer, dropoutLayer in zip(self.lstmLayers, self.dropoutLayers):
            inputs, hiddenState = lstmLayer(inputs)
            inputs = dropoutLayer(inputs)

        # Select last time-step output
        inputs = inputs[:, -1, :]
        inputs = self.finalDropout(inputs)
        prediction = self.outputLayer(inputs)

        return prediction
