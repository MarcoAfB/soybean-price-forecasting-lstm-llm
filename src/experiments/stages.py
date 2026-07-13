def WorkflowStage(**values):

    defaults = {"expectedOutputs": ()}
    return dict(**{**defaults, **values})


canonicalStages = (
    WorkflowStage(
        order=1,
        stageId="time_series_processing",
        name="Time Series Processing",
        runAfter=(),
        artifactDependencies=(),
        tasks=(
            "load raw time series",
            "validate chronology",
            "detect missing dates",
            "detect duplicate records",
            "detect invalid values",
            "perform data corrections",
            "generate processed time series dataset",
        ),
        expectedOutputs=(
            "data/processed/prices/prices.csv",
            "data/processed/prices/correlacao_precos.json",
        ),
    ),
    WorkflowStage(
        order=2,
        stageId="news_collection",
        name="News Collection",
        runAfter=("time_series_processing",),
        artifactDependencies=(),
        tasks=(
            "execute all news scraping scripts",
            "collect article metadata",
            "collect article content",
            "store raw news corpus",
        ),
        expectedOutputs=(
            "data/raw/news/noticias_agricolas_news.csv",
            "data/raw/news/canal_rural_news.csv",
            "data/raw/news/globo_rural_news.csv",
            "data/raw/news/resumoColetaNoticias.json",
        ),
    ),
    WorkflowStage(
        order=3,
        stageId="news_processing",
        name="News Processing",
        runAfter=("news_collection",),
        artifactDependencies=("news_collection",),
        tasks=(
            "remove records with null news fields",
            "preserve article text",
            "remove duplicate titles keeping the first occurrence",
            "combine sources with deterministic date-string ordering",
            "generate processed news dataset",
        ),
        expectedOutputs=(
            "data/processed/news/noticias_agricolas_cleaned_news.csv",
            "data/processed/news/canal_rural_cleaned_news.csv",
            "data/processed/news/globo_rural_cleaned_news.csv",
            "data/processed/news/cleaned_news.csv",
        ),
    ),
    WorkflowStage(
        order=4,
        stageId="llm_optimization",
        name="LLM Optimization",
        runAfter=("news_processing",),
        artifactDependencies=("news_processing",),
        tasks=(
            "create sentiment datasets",
            "execute Optuna optimization",
            "fine-tune LLM models",
            "select best configurations",
            "save checkpoints and studies",
        ),
        expectedOutputs=(
            "data/processed/sentiment/splits/tanh_train.csv",
            "data/processed/sentiment/splits/tanh_validation.csv",
            "data/processed/sentiment/splits/tanh_test.csv",
            "data/processed/sentiment/splits/probability_train.csv",
            "data/processed/sentiment/splits/probability_validation.csv",
            "data/processed/sentiment/splits/probability_test.csv",
            "outputs/optimization/llm/optimization_results_pt.json",
            "outputs/optimization/llm/optuna_study_pt.pkl",
            "outputs/optimization/llm/all_trials_pt.csv",
            "outputs/optimization/llm/manifesto_otimizacao_tanh.json",
            "outputs/optimization/llm/llm_probabilidade_optimization_results.json",
            "outputs/optimization/llm/llm_probabilidade_optuna_study.pkl",
            "outputs/optimization/llm/llm_probabilidade_all_trials.csv",
            "outputs/optimization/llm/manifesto_otimizacao_probabilidade.json",
            "outputs/llm_tanh/modelo_bert_final.pth",
            "outputs/llm_tanh/checkpoint_completo.pth",
            "outputs/llm_tanh/resultados_finais.json",
            "outputs/llm_tanh/manifesto_treinamento_tanh.json",
            "outputs/llm_probabilidade/modelo_llm_probabilidade_final.pth",
            "outputs/llm_probabilidade/complete_checkpoint.pth",
            "outputs/llm_probabilidade/final_results.json",
            "outputs/llm_probabilidade/manifesto_treinamento_probabilidade.json",
        ),
    ),
    WorkflowStage(
        order=5,
        stageId="sentiment_inference",
        name="Sentiment Inference",
        runAfter=("llm_optimization",),
        artifactDependencies=("news_processing", "llm_optimization"),
        tasks=(
            "run optimized LLMs on the news corpus",
            "generate scalar sentiment outputs",
            "generate probabilistic sentiment outputs",
            "aggregate daily sentiment features",
        ),
        expectedOutputs=(
            "data/processed/sentiment/tanh_sentiments.csv",
            "data/processed/sentiment/probability_sentiments.csv",
            "data/processed/sentiment/tanh_news_alignment.csv",
            "data/processed/sentiment/probability_news_alignment.csv",
            "data/processed/sentiment/resumoSentimentosTanh.json",
            "data/processed/sentiment/resumoSentimentosProbabilidade.json",
        ),
    ),
    WorkflowStage(
        order=6,
        stageId="forecasting_dataset_construction",
        name="Forecasting Dataset Construction",
        runAfter=("sentiment_inference",),
        artifactDependencies=("time_series_processing", "sentiment_inference"),
        tasks=(
            "align sentiment features with time series",
            "generate forecasting windows",
            "create final forecasting datasets",
        ),
        expectedOutputs=(
            "data/processed/forecasting/manifest.json",
            "data/processed/forecasting/lstm_baseline/train_inputs.npy",
            "data/processed/forecasting/lstm_baseline/train_targets.npy",
            "data/processed/forecasting/lstm_baseline/train_frame.csv",
            "data/processed/forecasting/lstm_baseline/validation_inputs.npy",
            "data/processed/forecasting/lstm_baseline/validation_targets.npy",
            "data/processed/forecasting/lstm_baseline/validation_frame.csv",
            "data/processed/forecasting/lstm_baseline/test_inputs.npy",
            "data/processed/forecasting/lstm_baseline/test_targets.npy",
            "data/processed/forecasting/lstm_baseline/test_frame.csv",
            "data/processed/forecasting/lstm_baseline/normalizador.json",
            "data/processed/forecasting/lstm_baseline/manifest.json",
            "data/processed/forecasting/lstm_llm_tanh/train_inputs.npy",
            "data/processed/forecasting/lstm_llm_tanh/train_targets.npy",
            "data/processed/forecasting/lstm_llm_tanh/train_frame.csv",
            "data/processed/forecasting/lstm_llm_tanh/train_features.npy",
            "data/processed/forecasting/lstm_llm_tanh/validation_inputs.npy",
            "data/processed/forecasting/lstm_llm_tanh/validation_targets.npy",
            "data/processed/forecasting/lstm_llm_tanh/validation_frame.csv",
            "data/processed/forecasting/lstm_llm_tanh/validation_features.npy",
            "data/processed/forecasting/lstm_llm_tanh/test_inputs.npy",
            "data/processed/forecasting/lstm_llm_tanh/test_targets.npy",
            "data/processed/forecasting/lstm_llm_tanh/test_frame.csv",
            "data/processed/forecasting/lstm_llm_tanh/test_features.npy",
            "data/processed/forecasting/lstm_llm_tanh/normalizador.json",
            "data/processed/forecasting/lstm_llm_tanh/manifest.json",
            "data/processed/forecasting/lstm_llm_prob/train_inputs.npy",
            "data/processed/forecasting/lstm_llm_prob/train_targets.npy",
            "data/processed/forecasting/lstm_llm_prob/train_frame.csv",
            "data/processed/forecasting/lstm_llm_prob/train_features.npy",
            "data/processed/forecasting/lstm_llm_prob/validation_inputs.npy",
            "data/processed/forecasting/lstm_llm_prob/validation_targets.npy",
            "data/processed/forecasting/lstm_llm_prob/validation_frame.csv",
            "data/processed/forecasting/lstm_llm_prob/validation_features.npy",
            "data/processed/forecasting/lstm_llm_prob/test_inputs.npy",
            "data/processed/forecasting/lstm_llm_prob/test_targets.npy",
            "data/processed/forecasting/lstm_llm_prob/test_frame.csv",
            "data/processed/forecasting/lstm_llm_prob/test_features.npy",
            "data/processed/forecasting/lstm_llm_prob/normalizador.json",
            "data/processed/forecasting/lstm_llm_prob/manifest.json",
        ),
    ),
    WorkflowStage(
        order=7,
        stageId="lstm_optimization",
        name="LSTM Optimization",
        runAfter=("forecasting_dataset_construction",),
        artifactDependencies=("forecasting_dataset_construction",),
        tasks=(
            "execute Optuna optimization",
            "optimize forecasting architectures",
            "save studies and checkpoints",
        ),
        expectedOutputs=(
            "outputs/optimization/lstm/lstm_optimization_results.json",
            "outputs/optimization/lstm/manifesto_otimizacao_lstm.json",
            "outputs/optimization/lstm/lstm_llm_tanh_optimization_results.json",
            "outputs/optimization/lstm/manifesto_otimizacao_lstm_tanh.json",
            "outputs/optimization/lstm/lstm_llm_probability_optimization_results.json",
            "outputs/optimization/lstm/manifesto_otimizacao_lstm_probabilidade.json",
        ),
    ),
    WorkflowStage(
        order=8,
        stageId="final_model_training",
        name="Final Model Training",
        runAfter=("lstm_optimization",),
        artifactDependencies=("forecasting_dataset_construction", "lstm_optimization"),
        tasks=(
            "train selected architectures",
            "generate forecasts",
            "save predictions",
        ),
        expectedOutputs=(
            "outputs/lstm_baseline/modelo_lstm_final.pth",
            "outputs/lstm_baseline/checkpoint_completo.pth",
            "outputs/lstm_baseline/normalizador.pkl",
            "outputs/lstm_baseline/resultados_finais.json",
            "outputs/lstm_baseline/previsoes_teste.csv",
            "outputs/lstm_baseline/resultados_treinamento.png",
            "outputs/lstm_baseline/manifesto_treinamento_lstm.json",
            "outputs/lstm_llm_tanh/modelo_lstm_llm_tanh_final.pth",
            "outputs/lstm_llm_tanh/checkpoint_completo.pth",
            "outputs/lstm_llm_tanh/normalizador.pkl",
            "outputs/lstm_llm_tanh/resultados_finais.json",
            "outputs/lstm_llm_tanh/previsoes_teste.csv",
            "outputs/lstm_llm_tanh/resultados_treinamento.png",
            "outputs/lstm_llm_tanh/manifesto_treinamento_lstm_tanh.json",
            "outputs/lstm_llm_prob/modelo_lstm_llm_probabilidade_final.pth",
            "outputs/lstm_llm_prob/checkpoint_completo.pth",
            "outputs/lstm_llm_prob/normalizador.pkl",
            "outputs/lstm_llm_prob/resultados_finais.json",
            "outputs/lstm_llm_prob/previsoes_teste.csv",
            "outputs/lstm_llm_prob/resultados_treinamento.png",
            "outputs/lstm_llm_prob/manifesto_treinamento_lstm_probabilidade.json",
            "outputs/lstm_llm_tanh_e2e/modelo_completo.pth",
            "outputs/lstm_llm_tanh_e2e/checkpoint_completo.pth",
            "outputs/lstm_llm_tanh_e2e/normalizador.pkl",
            "outputs/lstm_llm_tanh_e2e/resultados_finais.json",
            "outputs/lstm_llm_tanh_e2e/previsoes_teste.csv",
            "outputs/lstm_llm_tanh_e2e/resultados_treinamento.png",
            "outputs/lstm_llm_tanh_e2e/manifesto_treinamento_lstm_llm_tanh.json",
            "outputs/lstm_llm_prob_e2e/modelo_completo.pth",
            "outputs/lstm_llm_prob_e2e/checkpoint_completo.pth",
            "outputs/lstm_llm_prob_e2e/normalizador.pkl",
            "outputs/lstm_llm_prob_e2e/resultados_finais.json",
            "outputs/lstm_llm_prob_e2e/previsoes_teste.csv",
            "outputs/lstm_llm_prob_e2e/resultados_treinamento.png",
            "outputs/lstm_llm_prob_e2e/manifesto_treinamento_lstm_llm_probabilidade.json",
        ),
    ),
    WorkflowStage(
        order=9,
        stageId="statistical_evaluation",
        name="Statistical Evaluation",
        runAfter=("final_model_training",),
        artifactDependencies=("final_model_training",),
        tasks=("MSE", "MAE", "MAPE", "MCS"),
        expectedOutputs=(
            "outputs/evaluation/statistical/erros_quadrados.csv",
            "outputs/evaluation/statistical/erros_alta_variacao.csv",
            "outputs/evaluation/statistical/erros_piores_dias.csv",
            "outputs/evaluation/statistical/previsoes_alinhadas.csv",
            "outputs/evaluation/statistical/resumos_modelos.csv",
            "outputs/evaluation/statistical/resultados_mcs.json",
            "outputs/evaluation/statistical/manifesto_avaliacao_estatistica.json",
        ),
    ),
    WorkflowStage(
        order=10,
        stageId="economic_evaluation",
        name="Economic Evaluation",
        runAfter=("statistical_evaluation",),
        artifactDependencies=("final_model_training",),
        tasks=(
            "cumulative returns",
            "Sharpe ratio",
            "maximum drawdown",
            "paired block bootstrap",
        ),
        expectedOutputs=(
            "outputs/evaluation/economic/sinais.csv",
            "outputs/evaluation/economic/retornos_modelos.csv",
            "outputs/evaluation/economic/resultados_bootstrap.json",
            "outputs/evaluation/economic/diferencas_bootstrap.csv",
            "outputs/evaluation/economic/manifesto_avaliacao_economica.json",
        ),
    ),
    WorkflowStage(
        order=11,
        stageId="benchmarking_reporting",
        name="Benchmarking and Reporting",
        runAfter=("economic_evaluation",),
        artifactDependencies=("statistical_evaluation", "economic_evaluation"),
        tasks=(
            "compare all architectures",
            "generate tables",
            "generate figures",
            "generate publication artifacts",
        ),
        expectedOutputs=(
            "outputs/reports/metricas_modelos.csv",
            "outputs/reports/p_valores_mcs.csv",
            "outputs/reports/resultados_economicos.csv",
            "outputs/reports/resumos_estatisticos.csv",
            "outputs/reports/previsoes_alinhadas.csv",
            "outputs/reports/comparacao_previsoes.png",
            "outputs/reports/tabelas/metricas_modelos.tex",
            "outputs/reports/tabelas/p_valores_mcs.tex",
            "outputs/reports/tabelas/resultados_economicos.tex",
            "outputs/reports/tabelas/resumos_estatisticos.tex",
            "outputs/reports/resumo_relatorio.md",
            "outputs/reports/manifest.json",
        ),
    ),
)


def validateCanonicalOrder(stages = canonicalStages):

    stageList = list(stages)
    if not stageList:
        raise ValueError("Workflow must define at least one stage.")

    orders = [stage["order"] for stage in stageList]
    expectedOrders = list(range(1, len(stageList) + 1))
    if orders != expectedOrders:
        raise ValueError(f"Workflow orders must be contiguous: {expectedOrders}.")

    stageIds = [stage["stageId"] for stage in stageList]
    if len(stageIds) != len(set(stageIds)):
        raise ValueError("Workflow stage identifiers must be unique.")

    knownOrders = {}
    for stage in stageList:
        references = stage["runAfter"] + stage["artifactDependencies"]
        for dependency in references:
            if dependency not in knownOrders:
                raise ValueError(
                    f"Stage '{stage['stageId']}' depends on '{dependency}' before it is defined."
                )
            if knownOrders[dependency] >= stage["order"]:
                raise ValueError(
                    f"Stage '{stage['stageId']}' must depend only on earlier stages."
                )
        knownOrders[stage["stageId"]] = stage["order"]


def getStage(stageId):

    for stage in canonicalStages:
        if stage["stageId"] == stageId:
            return stage
    raise KeyError(f"Unknown canonical stage: {stageId}")
