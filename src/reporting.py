import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.common.config.files import loadMapping as readMapping, resolvePath, writeJson


def ReportModelSource(
    resultPath,
    checkpointPath,
    predictionKey = "predicoes",
):

    return dict(
        resultPath=resultPath,
        checkpointPath=checkpointPath,
        predictionKey=predictionKey,
    )


def ReportConfig(**values):
    defaults = {
        "testSize": 490,
        "priceColumn": "preco",
        "writePredictionPlot": True,
        "modelMetricsFilename": "metricas_modelos.csv",
        "mcsFilename": "p_valores_mcs.csv",
        "economicFilename": "resultados_economicos.csv",
        "statisticalSummaryFilename": "resumos_estatisticos.csv",
        "predictionTableFilename": "previsoes_alinhadas.csv",
        "writePredictionTable": True,
        "writeLatexTables": True,
        "latexDirectory": "tabelas",
        "predictionPlotFilename": "comparacao_previsoes.png",
        "manifestFilename": "manifest.json",
        "summaryFilename": "resumo_relatorio.md",
        "writeSummaryPage": True,
    }
    return dict(**{**defaults, **values})


ReportResult = dict


def runReport(config):

    config["outputDirectory"].mkdir(parents=True, exist_ok=True)
    modelMetrics = buildModelMetricTable(config["models"])
    mcsValues = buildMcsTable(config["statisticalDirectory"] / "resultados_mcs.json")
    economicValues = buildEconomicTable(
        config["economicDirectory"] / "resultados_bootstrap.json"
    )
    statisticalSummaries = loadStatisticalSummaryTable(
        config["statisticalDirectory"] / "resumos_modelos.csv"
    )

    outputPaths = {
        "model_metrics": config["outputDirectory"] / config["modelMetricsFilename"],
        "mcs_values": config["outputDirectory"] / config["mcsFilename"],
        "economic_values": config["outputDirectory"] / config["economicFilename"],
        "statistical_summaries": (
            config["outputDirectory"] / config["statisticalSummaryFilename"]
        ),
    }
    modelMetrics.to_csv(outputPaths["model_metrics"], index=False)
    mcsValues.to_csv(outputPaths["mcs_values"], index=False)
    economicValues.to_csv(outputPaths["economic_values"], index=False)
    statisticalSummaries.to_csv(outputPaths["statistical_summaries"], index=False)

    latexCount = 0
    if config["writeLatexTables"]:
        latexPaths = writeLatexTables(
            {
                "metricas_modelos": modelMetrics,
                "p_valores_mcs": mcsValues,
                "resultados_economicos": economicValues,
                "resumos_estatisticos": statisticalSummaries,
            },
            config["outputDirectory"] / config["latexDirectory"],
        )
        latexCount = len(latexPaths)
        for tableName, path in latexPaths.items():
            outputPaths[f"latex_{tableName}"] = path

    predictionCount = 0
    alignedPredictionTable = None
    if config["writePredictionPlot"] or config["writePredictionTable"]:
        priceFrame = pd.read_csv(config["priceDataPath"])
        predictions = loadCheckpointPredictions(config["models"])
        actual, alignedPredictions = buildForecastPlotInputs(
            priceFrame[config["priceColumn"]].to_numpy(),
            predictions,
            testSize=config["testSize"],
        )
        predictionCount = len(actual)
        alignedPredictionTable = buildPredictionTable(actual, alignedPredictions)
        if config["writePredictionTable"]:
            outputPaths["aligned_predictions"] = (
                config["outputDirectory"] / config["predictionTableFilename"]
            )
            alignedPredictionTable.to_csv(
                outputPaths["aligned_predictions"],
                index=False,
            )
        if config["writePredictionPlot"]:
            outputPaths["prediction_plot"] = writePredictionPlot(
                alignedPredictions,
                actual,
                config["outputDirectory"] / config["predictionPlotFilename"],
            )

    rowCounts = {
        "metricas_modelos": int(len(modelMetrics)),
        "p_valores_mcs": int(len(mcsValues)),
        "resultados_economicos": int(len(economicValues)),
        "resumos_estatisticos": int(len(statisticalSummaries)),
        "previsoes": int(predictionCount),
        "tabelas_latex": int(latexCount),
    }
    if config["writeSummaryPage"]:
        outputPaths["summary_page"] = config["outputDirectory"] / config["summaryFilename"]
        outputPaths["summary_page"].write_text(
            buildReportSummary(
                modelMetrics,
                mcsValues,
                economicValues,
                statisticalSummaries,
                rowCounts,
            ),
            encoding="utf-8",
        )
    outputPaths["manifest"] = config["outputDirectory"] / config["manifestFilename"]
    writeJson(
        outputPaths["manifest"],
        buildReportManifest(config, outputPaths, rowCounts),
    )
    return ReportResult(
        modelMetrics=modelMetrics,
        mcsValues=mcsValues,
        economicValues=economicValues,
        statisticalSummaries=statisticalSummaries,
        alignedPredictions=alignedPredictionTable,
        outputPaths=outputPaths,
    )


def buildModelMetricTable(models):

    rows = []
    countFields = (
        "numeroParametros",
        "numeroParametrosTotal",
        "numeroParametrosTreinaveis",
        "numeroParametrosCabecaLLM",
        "numeroParametrosTreinaviisLLM",
        "numeroParametrosLSTM",
    )
    for modelName, source in models.items():
        data = loadJson(source["resultPath"])
        testMetrics = data["metricas_teste"]
        row = {
            "modelo": modelName,
            "mse": float(testMetrics["mse"]),
            "rmse": float(testMetrics["rmse"]),
            "mae": float(testMetrics["mae"]),
            "r2": float(testMetrics["r2"]),
            "mape": float(testMetrics["mape"]),
            "melhorEpoca": data.get("melhorEpoca"),
            "melhorPerdaValidacao": data.get("melhorPerdaValidacao"),
            "melhorMapeValidacao": data.get("melhorMapeValidacao"),
        }
        for field in countFields:
            row[field] = data.get(field)
        rows.append(row)
    return pd.DataFrame(rows)


def buildMcsTable(path):

    data = loadJson(path)
    rows = []
    for caseName, values in data.items():
        included = set(values.get("modelos_incluidos", []))
        excluded = set(values.get("modelos_excluidos", []))
        for modelName, pValue in values.get("p_valores", {}).items():
            rows.append(
                {
                    "caso": caseName,
                    "modelo": modelName,
                    "p_valor": float(pValue),
                    "incluido": modelName in included,
                    "excluido": modelName in excluded,
                    "alpha": float(values["alpha"]),
                }
            )
    return pd.DataFrame(rows)


def buildEconomicTable(path):

    data = loadJson(path)
    rows = []
    for modelName, byBlock in data["modelos"].items():
        for blockLength, values in byBlock.items():
            row = {
                "modelo": modelName,
                "tamanho_bloco": int(blockLength),
            }
            row.update(values)
            rows.append(row)
    return pd.DataFrame(rows)


def loadStatisticalSummaryTable(path):

    return pd.read_csv(path)


def writeLatexTables(
    tables,
    outputDirectory,
):

    outputDirectory.mkdir(parents=True, exist_ok=True)
    paths = {}
    for tableName, frame in tables.items():
        path = outputDirectory / f"{tableName}.tex"
        path.write_text(
            frame.to_latex(index=False, escape=False),
            encoding="utf-8",
        )
        paths[tableName] = path
    return paths


def loadCheckpointPredictions(
    models,
):

    predictions = {}
    for modelName, source in models.items():
        checkpoint = torch.load(
            source["checkpointPath"],
            map_location="cpu",
            weights_only=False,
        )
        predictions[modelName] = np.asarray(
            checkpoint["metricas_teste"][source["predictionKey"]]
        )
    return predictions


def buildForecastPlotInputs(
    prices,
    modelPredictions,
    testSize,
):

    priceValues = np.asarray(prices, dtype=float)[-testSize:]
    predictions = {
        modelName: np.asarray(values, dtype=float).reshape(-1)
        for modelName, values in modelPredictions.items()
    }
    minimumSize = min(len(priceValues), *(len(values) for values in predictions.values()))
    actual = priceValues[-minimumSize:]
    aligned = {
        modelName: values[-minimumSize:]
        for modelName, values in predictions.items()
    }
    return actual, aligned


def buildPredictionTable(
    actual,
    modelPredictions,
):

    rows = {"real": np.asarray(actual, dtype=float)}
    for modelName, values in modelPredictions.items():
        rows[modelName] = np.asarray(values, dtype=float)
    return pd.DataFrame(rows)


def buildReportSummary(
    modelMetrics,
    mcsValues,
    economicValues,
    statisticalSummaries,
    rowCounts,
):

    modelNames = ", ".join(modelMetrics["modelo"].astype(str).tolist())
    caseNames = ", ".join(sorted(mcsValues["caso"].astype(str).unique()))
    economicNames = ", ".join(sorted(economicValues["modelo"].astype(str).unique()))
    summaryNames = ", ".join(statisticalSummaries["modelo"].astype(str).tolist())
    lines = [
        "# Relatorio de Previsoes",
        "",
        "## Modelos",
        modelNames,
        "",
        "## Casos MCS",
        caseNames,
        "",
        "## Resultados Economicos",
        economicNames,
        "",
        "## Resumos Estatisticos",
        summaryNames,
        "",
        "## Contagens",
    ]
    for key, value in rowCounts.items():
        lines.append(f"- {key}: {value}")
    lines.append("")
    return "\n".join(lines)


def buildReportManifest(
    config,
    outputPaths,
    rowCounts,
):

    return {
        "arquivos": {
            key: str(path)
            for key, path in sorted(outputPaths.items())
            if key != "manifest"
        },
        "entradas": {
            "precos": str(config["priceDataPath"]),
            "estatistica": str(config["statisticalDirectory"]),
            "economia": str(config["economicDirectory"]),
            "modelos": {
                modelName: {
                    "resultado": str(source["resultPath"]),
                    "checkpoint": str(source["checkpointPath"]),
                    "chave_previsao": source["predictionKey"],
                }
                for modelName, source in config["models"].items()
            },
        },
        "linhas": rowCounts,
    }


def loadReportConfig(
    configPath,
    projectRoot = None,
):

    data = readMapping(
        configPath,
        "Report configuration must parse to a mapping.",
    )
    root = (projectRoot or Path.cwd()).resolve()
    models = {
        str(modelName): ReportModelSource(
            resultPath=resolvePath(root, values["checkpoint_dir"])
            / str(values.get("results_filename", "resultados_finais.json")),
            checkpointPath=resolvePath(root, values["checkpoint_dir"])
            / str(values.get("checkpoint_filename", "checkpoint_completo.pth")),
            predictionKey=str(values.get("prediction_key", "predicoes")),
        )
        for modelName, values in data["models"].items()
    }
    output = data.get("output", {})
    plot = output.get("prediction_plot", {})
    return ReportConfig(
        priceDataPath=resolvePath(root, data["data"]["price_data_path"]),
        models=models,
        statisticalDirectory=resolvePath(
            root, data["evaluation"]["statistical_directory"]
        ),
        economicDirectory=resolvePath(root, data["evaluation"]["economic_directory"]),
        outputDirectory=resolvePath(root, output["directory"]),
        testSize=int(data["data"].get("test_size", 490)),
        priceColumn=str(data["data"].get("price_value_column", "preco")),
        writePredictionPlot=bool(plot.get("enabled", True)),
        modelMetricsFilename=str(
            output.get("model_metrics_filename", "metricas_modelos.csv")
        ),
        mcsFilename=str(output.get("mcs_filename", "p_valores_mcs.csv")),
        economicFilename=str(
            output.get("economic_filename", "resultados_economicos.csv")
        ),
        statisticalSummaryFilename=str(
            output.get("statistical_summary_filename", "resumos_estatisticos.csv")
        ),
        predictionTableFilename=str(
            output.get("prediction_table_filename", "previsoes_alinhadas.csv")
        ),
        writePredictionTable=bool(output.get("write_prediction_table", True)),
        writeLatexTables=bool(output.get("write_latex_tables", True)),
        latexDirectory=str(output.get("latex_directory", "tabelas")),
        predictionPlotFilename=str(
            plot.get("filename", "comparacao_previsoes.png")
        ),
        manifestFilename=str(output.get("manifest_filename", "manifest.json")),
        summaryFilename=str(output.get("summary_filename", "resumo_relatorio.md")),
        writeSummaryPage=bool(output.get("write_summary_page", True)),
    )


def main(argv = None):

    parser = argparse.ArgumentParser(description="Assemble forecasting report files.")
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args(argv)
    result = runReport(loadReportConfig(args.config))
    print(f"output: {result['outputPaths']['manifest'].parent}")
    return 0


def writePredictionPlot(
    predictions,
    actual,
    outputPath,
):
    from src.visualization.forecast_plots import plotModelComparison

    return plotModelComparison(
        predictions,
        actual,
        outputPath,
        title="Forecasting Model Comparison",
        dpi=300,
        show=False,
    )


def loadJson(path):
    return json.loads(path.read_text(encoding="utf-8"))
