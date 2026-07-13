windowSizes = [5, 10, 15, 20, 30]
hiddenSizeChoices = [4, 8, 16, 32, 64, 128, 256, 512, 1024]
optimizerChoices = ["AdamW", "SGD", "RMSprop"]
schedulerChoices = ["ReduceLROnPlateau", "CosineAnnealing", "StepLR"]
batchSizeChoices = [1, 4, 8, 16, 32]


class LSTMLLMProbSearchSpace:

    name = "lstm_llm_probability"
    inputSize = 4
    windowSizes = tuple(windowSizes)

    def sample(self, trial):

        windowSize = trial.suggest_categorical("window_size", windowSizes)
        numLstmBlocks = trial.suggest_int("num_lstm_blocks", 1, 5)

        hiddenSizes = []
        for i in range(numLstmBlocks):
            hiddenSize = trial.suggest_categorical(
                f"hidden_size_layer_{i}", hiddenSizeChoices
            )
            hiddenSizes.append(hiddenSize)

        numLayersPerBlock = trial.suggest_int("num_layers_per_block", 1, 3)
        dropout = trial.suggest_float("dropout", 0.1, 0.5)
        bidirectional = trial.suggest_categorical("bidirectional", [True, False])

        optimizerName = trial.suggest_categorical("optimizer", optimizerChoices)
        learningRate = trial.suggest_float("learning_rate", 1e-5, 1e-2, log=True)
        weightDecay = trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True)

        useScheduler = trial.suggest_categorical("use_scheduler", [True, False])
        schedulerName = None
        if useScheduler:
            schedulerName = trial.suggest_categorical("scheduler", schedulerChoices)

        useWarmup = trial.suggest_categorical("use_warmup", [True, False])
        warmupEpochs = 0
        if useWarmup:
            warmupEpochs = trial.suggest_int("warmup_epochs", 1, 5)

        batchSize = trial.suggest_categorical("batch_size", batchSizeChoices)

        return {
            "input_size": self.inputSize,
            "window_size": windowSize,
            "num_lstm_blocks": numLstmBlocks,
            "hidden_sizes": hiddenSizes,
            "num_layers_per_block": numLayersPerBlock,
            "dropout": dropout,
            "bidirectional": bidirectional,
            "optimizer": optimizerName,
            "learning_rate": learningRate,
            "weight_decay": weightDecay,
            "use_scheduler": useScheduler,
            "scheduler": schedulerName,
            "use_warmup": useWarmup,
            "warmup_epochs": warmupEpochs,
            "batch_size": batchSize,
        }
