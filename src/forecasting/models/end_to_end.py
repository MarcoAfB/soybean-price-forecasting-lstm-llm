import torch
from torch import Tensor, nn

from src.common.transformers_compat import disableTransformersTorchvision
from src.sentiment.selection import selectDailyArticles


disableTransformersTorchvision()

from transformers import PreTrainedTokenizerBase


class EndToEndProbabilisticPredictor(nn.Module):

    def __init__(
        self,
        llmModel,
        tokenizer,
        lstmModel,
        newsBatchSize = 3,
        maxNews = 20,
        numUnfreezeLayers = 2,
        maxTokenLength = 512,
        device = "cpu",
    ):
        super().__init__()

        self.llmModel = llmModel
        self.tokenizer = tokenizer
        self.maxTokenLength = maxTokenLength
        self.deviceStr = device

        for param in self.llmModel.parameters():
            param.requires_grad = False

        for attrName in (
            "feature_layer",
            "featureLayer",
            "classifier",
            "sentiment_head",
            "sentimentHead",
        ):
            enableParameters(getattr(self.llmModel, attrName, None))

        self.unfreezeLastBaseLayers(numUnfreezeLayers)

        self.lstmModel = lstmModel
        self.newsBatchSize = newsBatchSize
        self.maxNews = maxNews

        # Neutral probability for days with no news [neg, neu, pos]
        self.register_buffer(
            "neutralProbabilities",
            torch.tensor([[0.33, 0.34, 0.33]], dtype=torch.float32),
        )

    def unfreezeLastBaseLayers(self, numLayers = 2):
        layers = None

        if hasattr(self.llmModel, "base_model"):
            base = self.llmModel.base_model
        elif hasattr(self.llmModel, "baseModel"):
            base = self.llmModel.baseModel
        else:
            base = self.llmModel

        if hasattr(base, "encoder") and hasattr(base.encoder, "layer"):
            layers = base.encoder.layer
        elif hasattr(base, "h"):
            layers = base.h
        elif hasattr(base, "transformer") and hasattr(base.transformer, "layer"):
            layers = base.transformer.layer
        elif hasattr(base, "model") and hasattr(base.model, "layers"):
            layers = base.model.layers

        if layers is not None and len(layers) > 0:
            for layer in layers[-min(numLayers, len(layers)):]:
                for param in layer.parameters():
                    param.requires_grad = True

    def forward(
        self,
        priceSequence,
        multiNewsSequence,
    ):
        batchSize, seqLen, featureCount = priceSequence.shape
        probabilityFeatures = []

        for batchIdx in range(batchSize):
            sequenceFeatures = []

            for timeIdx in range(seqLen):
                dayNews = multiNewsSequence[batchIdx][timeIdx]

                if not dayNews or len(dayNews) == 0:
                    sequenceFeatures.append(
                        self.neutralProbabilities.clone().squeeze(0)
                    )
                else:
                    if len(dayNews) > self.maxNews:
                        dayNews = selectDailyArticles(dayNews, self.maxNews)

                    dayProbs = []
                    for startIdx in range(
                        0, len(dayNews), self.newsBatchSize
                    ):
                        chunk = dayNews[startIdx : startIdx + self.newsBatchSize]

                        # Truncate very long texts to control tokenization cost.
                        processedTexts = []
                        for text in chunk:
                            words = text.split()
                            if len(words) > 400:
                                text = " ".join(words[:400])
                            processedTexts.append(text)

                        encoded = self.tokenizer(
                            processedTexts,
                            padding=True,
                            truncation=True,
                            return_tensors="pt",
                            max_length=self.maxTokenLength,
                        ).to(self.deviceStr)

                        probs = predictProbabilities(self.llmModel, encoded)
                        dayProbs.append(probs)
                        del encoded

                    dayProbsTensor = torch.cat(dayProbs, dim=0)
                    avgProbs = torch.mean(dayProbsTensor, dim=0)
                    sequenceFeatures.append(avgProbs)
                    del dayProbsTensor

            probabilityFeatures.append(torch.stack(sequenceFeatures))

        probabilityFeaturesTensor = torch.stack(probabilityFeatures)
        fullFeatures = torch.cat(
            [priceSequence, probabilityFeaturesTensor], dim=-1
        )

        return self.lstmModel(fullFeatures)


class EndToEndTanhPredictor(nn.Module):

    def __init__(
        self,
        llmModel,
        tokenizer,
        lstmModel,
        newsBatchSize = 3,
        maxNews = 20,
        numUnfreezeLayers = 2,
        maxTokenLength = 512,
        device = "cpu",
    ):
        super().__init__()

        self.llmModel = llmModel
        self.tokenizer = tokenizer
        self.maxTokenLength = maxTokenLength
        self.deviceStr = device

        for param in self.llmModel.parameters():
            param.requires_grad = False

        for attrName in (
            "feature_layer",
            "featureLayer",
            "classifier",
            "sentiment_head",
            "sentimentHead",
        ):
            enableParameters(getattr(self.llmModel, attrName, None))

        self.unfreezeLastBaseLayers(numUnfreezeLayers)

        self.lstmModel = lstmModel
        self.newsBatchSize = newsBatchSize
        self.maxNews = maxNews

        # Neutral scalar sentiment for days with no news
        self.register_buffer(
            "neutralSentiment",
            torch.tensor([0.0], dtype=torch.float32),
        )

    def unfreezeLastBaseLayers(self, numLayers = 2):
        layers = None

        if hasattr(self.llmModel, "base_model"):
            base = self.llmModel.base_model
        elif hasattr(self.llmModel, "baseModel"):
            base = self.llmModel.baseModel
        else:
            base = self.llmModel

        if hasattr(base, "encoder") and hasattr(base.encoder, "layer"):
            layers = base.encoder.layer
        elif hasattr(base, "h"):
            layers = base.h
        elif hasattr(base, "transformer") and hasattr(base.transformer, "layer"):
            layers = base.transformer.layer
        elif hasattr(base, "model") and hasattr(base.model, "layers"):
            layers = base.model.layers

        if layers is not None and len(layers) > 0:
            for layer in layers[-min(numLayers, len(layers)):]:
                for param in layer.parameters():
                    param.requires_grad = True

    def forward(
        self,
        priceSequence,
        multiNewsSequence,
    ):
        batchSize, seqLen, featureCount = priceSequence.shape
        sentimentFeatures = []

        for batchIdx in range(batchSize):
            sequenceFeatures = []

            for timeIdx in range(seqLen):
                dayNews = multiNewsSequence[batchIdx][timeIdx]

                if not dayNews or len(dayNews) == 0:
                    sequenceFeatures.append(self.neutralSentiment.clone())
                else:
                    if len(dayNews) > self.maxNews:
                        dayNews = selectDailyArticles(dayNews, self.maxNews)

                    daySentiments = []
                    for startIdx in range(
                        0, len(dayNews), self.newsBatchSize
                    ):
                        chunk = dayNews[startIdx : startIdx + self.newsBatchSize]

                        processedTexts = []
                        for text in chunk:
                            words = text.split()
                            if len(words) > 400:
                                text = " ".join(words[:400])
                            processedTexts.append(text)

                        encoded = self.tokenizer(
                            processedTexts,
                            padding=True,
                            truncation=True,
                            return_tensors="pt",
                            max_length=self.maxTokenLength,
                        ).to(self.deviceStr)

                        sentiments = predictSentiment(self.llmModel, encoded)
                        daySentiments.append(sentiments)
                        del encoded

                    daySentimentsTensor = torch.cat(daySentiments, dim=0)
                    avgSentiment = torch.mean(daySentimentsTensor, dim=0)
                    sequenceFeatures.append(avgSentiment)
                    del daySentimentsTensor

            sentimentFeatures.append(torch.stack(sequenceFeatures))

        sentimentFeaturesTensor = torch.stack(sentimentFeatures)
        fullFeatures = torch.cat(
            [priceSequence, sentimentFeaturesTensor], dim=-1
        )

        return self.lstmModel(fullFeatures)


def enableParameters(module):
    if module is None:
        return
    for param in module.parameters():
        param.requires_grad = True


def predictProbabilities(
    model,
    encoded,
):
    predictor = getattr(model, "predict_probabilities", None)
    if predictor is None:
        predictor = getattr(model, "predictProbabilities", None)
    if predictor is not None:
        try:
            return predictor(
                inputIds=encoded["input_ids"],
                attentionMask=encoded["attention_mask"],
            )
        except TypeError:
            return predictor(**encoded)
    return torch.softmax(model(**encoded), dim=-1)


def predictSentiment(
    model,
    encoded,
):
    predictor = getattr(model, "predict_sentiment", None)
    if predictor is None:
        predictor = getattr(model, "predictSentiment", None)
    if predictor is not None:
        try:
            return predictor(
                inputIds=encoded["input_ids"],
                attentionMask=encoded["attention_mask"],
            )
        except TypeError:
            return predictor(**encoded)
    return model(**encoded)
