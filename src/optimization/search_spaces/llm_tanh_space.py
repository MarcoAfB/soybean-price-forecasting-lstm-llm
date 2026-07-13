modelChoices = [
    "lucas-leme/FinBERT-PT-BR",
    "neuralmind/bert-base-portuguese-cased",
    "distilbert-base-uncased",
    "ProsusAI/finbert",
    "openai-community/gpt2",
]
freezingChoices = [
    "none",
    "embeddings",
    "bottom_4",
    "bottom_8",
    "bottom_10",
    "all_except_last_2",
]
activationChoices = ["ReLU", "GELU", "Tanh", "LeakyReLU", "ELU", "SiLU"]


class TanhLLMSearchSpace:

    name = "llm_tanh"

    def sample(self, trial):
        modelName = trial.suggest_categorical("nomeModelo", modelChoices)
        freezingStrategy = trial.suggest_categorical(
            "estrategiaCongelamento",
            freezingChoices,
        )
        batchSize = trial.suggest_categorical("tamanhoLote", [8, 16, 32])
        learningRate = trial.suggest_float(
            "taxaAprendizado", 5e-6, 3e-2, log=True
        )
        weightDecay = trial.suggest_float(
            "decaimentoPeso", 1e-5, 1e-2, log=True
        )
        dropoutRate = trial.suggest_float("taxaDropout", 0.1, 0.4)
        hiddenSize = trial.suggest_categorical(
            "tamanhoOculto", [128, 256, 512, 1024]
        )
        activation = trial.suggest_categorical("ativacao", activationChoices)
        optimizer = trial.suggest_categorical(
            "otimizador", ["AdamW", "SGD", "RMSprop"]
        )
        useScheduler = trial.suggest_categorical("usarAgendador", [True, False])
        scheduler = None
        if useScheduler:
            scheduler = trial.suggest_categorical(
                "agendador",
                ["ReduceLROnPlateau", "CosineAnnealing", "StepLR"],
            )

        useScaler = trial.suggest_categorical("usarEscalonador", [True, False])

        return {
            "nomeModelo": modelName,
            "estrategiaCongelamento": freezingStrategy,
            "tamanhoLote": batchSize,
            "taxaAprendizado": learningRate,
            "decaimentoPeso": weightDecay,
            "taxaDropout": dropoutRate,
            "tamanhoOculto": hiddenSize,
            "ativacao": activation,
            "otimizador": optimizer,
            "usarAgendador": useScheduler,
            "agendador": scheduler,
            "usarEscalonador": useScaler,
            "numeroEpocas": 20,
            "paciencia": 3,
        }
