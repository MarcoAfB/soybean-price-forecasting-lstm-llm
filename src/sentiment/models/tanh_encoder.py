import torch
from torch import Tensor, nn

from src.common.transformers_compat import disableTransformersTorchvision


disableTransformersTorchvision()


class TanhSentimentEncoder(nn.Module):

    def __init__(
        self,
        modelName,
        dropoutRate,
        hiddenSize,
        activationName,
        freezingStrategy = "all_except_last_2",
        useGradientCheckpointing = True,
    ):
        super().__init__()

        self.modelName = modelName
        self.isGpt2 = "gpt2" in modelName.lower()

        try:
            if self.isGpt2:
                from transformers import GPT2Model

                self.baseModel = GPT2Model.from_pretrained(modelName)
            else:
                from transformers import AutoModel

                self.baseModel = AutoModel.from_pretrained(
                    modelName, trust_remote_code=True
                )
        except Exception:
            # Default to Portuguese BERT when the model family is unknown.
            from transformers import AutoModel

            self.baseModel = AutoModel.from_pretrained(
                "neuralmind/bert-base-portuguese-cased"
            )
            self.isGpt2 = False

        if hasattr(self.baseModel, "config"):
            self.baseModel.config.use_cache = False
            if self.isGpt2 and not hasattr(
                self.baseModel.config, "pad_token_id"
            ):
                self.baseModel.config.pad_token_id = (
                    self.baseModel.config.eos_token_id
                )

        self.applyFreezingStrategy(freezingStrategy)

        if useGradientCheckpointing and hasattr(
            self.baseModel,
            "gradient_checkpointing_enable",
        ):
            self.baseModel.gradient_checkpointing_enable()

        config = self.baseModel.config
        self.dropout = nn.Dropout(dropoutRate)

        if not self.isGpt2:
            self.attentionPooling = nn.Linear(config.hidden_size, 1)

        self.classifier = nn.Linear(config.hidden_size, hiddenSize)
        self.activation = self.getActivation(activationName)
        self.sentimentHead = nn.Linear(hiddenSize, 1)
        self.tanh = nn.Tanh()

        nn.init.xavier_uniform_(self.sentimentHead.weight)
        nn.init.zeros_(self.sentimentHead.bias)

    @staticmethod
    def getActivation(activationName):
        activations = {
            "ReLU": nn.ReLU(),
            "GELU": nn.GELU(),
            "Tanh": nn.Tanh(),
            "LeakyReLU": nn.LeakyReLU(0.1),
            "ELU": nn.ELU(),
            "SiLU": nn.SiLU(),
        }
        return activations.get(activationName, nn.ReLU())

    def applyFreezingStrategy(self, strategy):
        if strategy == "none":
            return

        if self.isGpt2:
            self.freezeGpt2(strategy)
        else:
            self.freezeBert(strategy)

    def freezeGpt2(self, strategy):
        if hasattr(self.baseModel, "wte"):
            if strategy in (
                "embeddings",
                "bottom_4",
                "bottom_8",
                "bottom_10",
                "all_except_last_2",
            ):
                for param in self.baseModel.wte.parameters():
                    param.requires_grad = False
                if hasattr(self.baseModel, "wpe"):
                    for param in self.baseModel.wpe.parameters():
                        param.requires_grad = False

        if hasattr(self.baseModel, "h"):
            numLayers = len(self.baseModel.h)
            freezeUntil = {
                "bottom_4": 4,
                "bottom_8": 8,
                "bottom_10": 10,
                "all_except_last_2": max(0, numLayers - 2),
            }.get(strategy, 0)

            for layerIndex in range(min(freezeUntil, numLayers)):
                for param in self.baseModel.h[layerIndex].parameters():
                    param.requires_grad = False

    def freezeBert(self, strategy):
        if hasattr(self.baseModel, "embeddings"):
            if strategy in (
                "embeddings",
                "bottom_4",
                "bottom_8",
                "bottom_10",
                "all_except_last_2",
            ):
                for param in self.baseModel.embeddings.parameters():
                    param.requires_grad = False

        if hasattr(self.baseModel, "encoder") and hasattr(
            self.baseModel.encoder, "layer"
        ):
            numLayers = len(self.baseModel.encoder.layer)
            freezeUntil = {
                "bottom_4": 4,
                "bottom_8": 8,
                "bottom_10": 10,
                "all_except_last_2": numLayers - 2,
            }.get(strategy, 0)

            for layerIndex in range(min(freezeUntil, numLayers)):
                for param in self.baseModel.encoder.layer[
                    layerIndex
                ].parameters():
                    param.requires_grad = False

    def forward(
        self,
        inputIds,
        attentionMask,
        **kwargs,
    ):
        outputs = self.baseModel(
            input_ids=inputIds,
            attention_mask=attentionMask,
            return_dict=True,
        )

        if self.isGpt2:
            hiddenStates = outputs.last_hidden_state
            batchSize = hiddenStates.size(0)
            sequenceLengths = attentionMask.sum(dim=1) - 1
            pooled = hiddenStates[
                torch.arange(batchSize, device=hiddenStates.device),
                sequenceLengths,
            ]
        else:
            hiddenStates = outputs.last_hidden_state
            attentionWeights = torch.softmax(
                self.attentionPooling(hiddenStates), dim=1
            )
            pooled = torch.sum(hiddenStates * attentionWeights, dim=1)

        pooled = self.dropout(pooled)
        features = self.classifier(pooled)
        features = self.activation(features)
        features = self.dropout(features)
        sentiment = self.tanh(self.sentimentHead(features))
        return sentiment

    def predictSentiment(
        self,
        inputIds,
        attentionMask,
        **kwargs,
    ):
        return self.forward(inputIds, attentionMask, **kwargs)
