"""
Proyecto Final: Estimación de Esfuerzo de Software
Análisis exploratorio, regresión lineal y evaluación estadística (NESMA).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from scipy.stats import friedmanchisquare, shapiro, normaltest, kstest
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# Rutas del proyecto
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "outputs" / "figures"
TABLE_DIR = ROOT / "outputs" / "tables"

DATASETS = {
    "Dataset A (429 observaciones)": DATA_DIR / "429.csv",
    "Dataset B (45 observaciones)": DATA_DIR / "45.csv",
}


def setup_style() -> None:
    """Configura estilo de gráficos con fondo claro."""
    plt.style.use("seaborn-v0_8-whitegrid")
    sns.set_theme(style="whitegrid")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.size": 11,
            "axes.labelsize": 12,
            "axes.titlesize": 13,
        }
    )


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = ["NESMA", "Esfuerzo"]
    return df


def descriptive_stats(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in ["NESMA", "Esfuerzo"]:
        s = df[col]
        rows.append(
            {
                "Variable": col,
                "Media": s.mean(),
                "Mediana": s.median(),
                "Desv. Estándar": s.std(ddof=1),
                "Mínimo": s.min(),
                "Q1": s.quantile(0.25),
                "Q2 (Mediana)": s.quantile(0.50),
                "Q3": s.quantile(0.75),
                "Máximo": s.max(),
            }
        )
    return pd.DataFrame(rows)


def fit_linear_regression(df: pd.DataFrame) -> dict:
    x = df["NESMA"].values.reshape(-1, 1)
    y = df["Esfuerzo"].values
    model = LinearRegression()
    model.fit(x, y)
    y_pred = model.predict(x)
    residuals = y - y_pred
    return {
        "model": model,
        "intercept": model.intercept_,
        "slope": model.coef_[0],
        "y_pred": y_pred,
        "residuals": residuals,
        "r2": r2_score(y, y_pred),
        "rmse": np.sqrt(mean_squared_error(y, y_pred)),
        "mae": mean_absolute_error(y, y_pred),
        "mape": np.mean(np.abs((y - y_pred) / y)) * 100,
    }


def fit_log_linear(df: pd.DataFrame) -> dict:
    """Modelo alternativo: log(Esfuerzo) ~ NESMA (comparación en Fase III)."""
    x = df["NESMA"].values.reshape(-1, 1)
    y = np.log(df["Esfuerzo"].values)
    model = LinearRegression()
    model.fit(x, y)
    y_pred_log = model.predict(x)
    y_pred = np.exp(y_pred_log)
    residuals = df["Esfuerzo"].values - y_pred
    return {
        "model": model,
        "intercept": model.intercept_,
        "slope": model.coef_[0],
        "y_pred": y_pred,
        "residuals": residuals,
        "r2": r2_score(df["Esfuerzo"].values, y_pred),
        "rmse": np.sqrt(mean_squared_error(df["Esfuerzo"].values, y_pred)),
        "mae": mean_absolute_error(df["Esfuerzo"].values, y_pred),
        "mape": np.mean(np.abs((df["Esfuerzo"].values - y_pred) / df["Esfuerzo"].values)) * 100,
    }


def normality_tests(residuals: np.ndarray) -> pd.DataFrame:
    sh_stat, sh_p = shapiro(residuals)
    dag_stat, dag_p = normaltest(residuals)
    ks_stat, ks_p = kstest(residuals, "norm", args=(residuals.mean(), residuals.std(ddof=1)))
    return pd.DataFrame(
        [
            {
                "Prueba": "Shapiro-Wilk",
                "H0": "Los residuos provienen de una distribución normal",
                "H1": "Los residuos no provienen de una distribución normal",
                "Estadístico": sh_stat,
                "p-valor": sh_p,
                "Decisión (alpha=0.05)": "No rechazar H0" if sh_p > 0.05 else "Rechazar H0",
            },
            {
                "Prueba": "D'Agostino-Pearson",
                "H0": "Los residuos provienen de una distribución normal",
                "H1": "Los residuos no provienen de una distribución normal",
                "Estadístico": dag_stat,
                "p-valor": dag_p,
                "Decisión (alpha=0.05)": "No rechazar H0" if dag_p > 0.05 else "Rechazar H0",
            },
            {
                "Prueba": "Kolmogorov-Smirnov",
                "H0": "Los residuos siguen una distribución normal",
                "H1": "Los residuos no siguen una distribución normal",
                "Estadístico": ks_stat,
                "p-valor": ks_p,
                "Decisión (alpha=0.05)": "No rechazar H0" if ks_p > 0.05 else "Rechazar H0",
            },
        ]
    )


def phase1_eda(name: str, df: pd.DataFrame, slug: str) -> dict:
    stats_df = descriptive_stats(df)
    stats_df.to_csv(TABLE_DIR / f"{slug}_estadisticos_descriptivos.csv", index=False)

    corr_pearson, p_pearson = stats.pearsonr(df["NESMA"], df["Esfuerzo"])
    corr_spearman, p_spearman = stats.spearmanr(df["NESMA"], df["Esfuerzo"])

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(df["NESMA"], bins=20, color="#4C72B0", edgecolor="white")
    axes[0].set_title(f"Histograma NESMA - {name}")
    axes[0].set_xlabel("Puntos de función NESMA")
    axes[0].set_ylabel("Frecuencia")

    axes[1].hist(df["Esfuerzo"], bins=20, color="#DD8452", edgecolor="white")
    axes[1].set_title(f"Histograma Esfuerzo - {name}")
    axes[1].set_xlabel("Esfuerzo (horas-hombre)")
    axes[1].set_ylabel("Frecuencia")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{slug}_histogramas.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.boxplot([df["NESMA"], df["Esfuerzo"]], tick_labels=["NESMA", "Esfuerzo"])
    ax.set_title(f"Diagramas de caja - {name}")
    ax.set_ylabel("Valor")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{slug}_boxplots.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.regplot(data=df, x="NESMA", y="Esfuerzo", scatter_kws={"alpha": 0.6}, line_kws={"color": "red"}, ax=ax)
    ax.set_title(f"Dispersión NESMA vs Esfuerzo - {name}")
    ax.set_xlabel("Puntos de función NESMA (X)")
    ax.set_ylabel("Esfuerzo en horas-hombre (Y)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{slug}_scatter_tendencia.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "stats": stats_df,
        "pearson_r": corr_pearson,
        "pearson_p": p_pearson,
        "spearman_r": corr_spearman,
        "spearman_p": p_spearman,
    }


def phase2_regression(name: str, df: pd.DataFrame, slug: str) -> dict:
    result = fit_linear_regression(df)
    intercept, slope = result["intercept"], result["slope"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].scatter(df["NESMA"], df["Esfuerzo"], alpha=0.6, label="Observaciones")
    x_line = np.linspace(df["NESMA"].min(), df["NESMA"].max(), 100)
    axes[0].plot(x_line, intercept + slope * x_line, color="red", label="Regresión lineal")
    axes[0].set_title(f"Modelo ajustado - {name}")
    axes[0].set_xlabel("NESMA")
    axes[0].set_ylabel("Esfuerzo")
    axes[0].legend()

    axes[1].scatter(result["y_pred"], result["residuals"], alpha=0.6)
    axes[1].axhline(0, color="red", linestyle="--")
    axes[1].set_title(f"Residuos vs Valores ajustados - {name}")
    axes[1].set_xlabel("Valores ajustados")
    axes[1].set_ylabel("Residuos")

    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{slug}_regresion_residuos.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(result["residuals"], bins=20, color="#55A868", edgecolor="white")
    axes[0].set_title(f"Histograma de residuos - {name}")
    axes[0].set_xlabel("Residuos")
    axes[0].set_ylabel("Frecuencia")

    stats.probplot(result["residuals"], dist="norm", plot=axes[1])
    axes[1].set_title(f"Q-Q plot - {name}")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{slug}_diagnostico_residuos.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    eq = f"Esfuerzo = {intercept:.4f} + {slope:.4f} * NESMA"
    metrics = pd.DataFrame(
        [
            {
                "Dataset": name,
                "Ecuación": eq,
                "R2": result["r2"],
                "RMSE": result["rmse"],
                "MAE": result["mae"],
                "MAPE (%)": result["mape"],
            }
        ]
    )
    metrics.to_csv(TABLE_DIR / f"{slug}_metricas_regresion_lineal.csv", index=False)
    return result


def phase3_evaluation(name: str, df: pd.DataFrame, slug: str, linear: dict) -> dict:
    log_model = fit_log_linear(df)
    norm_linear = normality_tests(linear["residuals"])
    norm_log = normality_tests(log_model["residuals"])

    norm_linear.to_csv(TABLE_DIR / f"{slug}_normalidad_lineal.csv", index=False)
    norm_log.to_csv(TABLE_DIR / f"{slug}_normalidad_log.csv", index=False)

    comparison = pd.DataFrame(
        [
            {
                "Modelo": "Regresión lineal",
                "R2": linear["r2"],
                "RMSE": linear["rmse"],
                "MAE": linear["mae"],
                "MAPE (%)": linear["mape"],
            },
            {
                "Modelo": "Regresión log-lineal",
                "R2": log_model["r2"],
                "RMSE": log_model["rmse"],
                "MAE": log_model["mae"],
                "MAPE (%)": log_model["mape"],
            },
        ]
    )
    comparison.to_csv(TABLE_DIR / f"{slug}_comparacion_modelos.csv", index=False)

    # Errores absolutos por observación para comparación pareada
    abs_err_linear = np.abs(df["Esfuerzo"].values - linear["y_pred"])
    abs_err_log = np.abs(df["Esfuerzo"].values - log_model["y_pred"])

    reject_norm = (norm_linear["p-valor"] < 0.05).any()

    if not reject_norm:
        f_stat, f_p = stats.f_oneway(abs_err_linear, abs_err_log)
        test_result = {
            "prueba": "ANOVA (comparación de errores absolutos entre modelos)",
            "estadistico": f_stat,
            "p_valor": f_p,
            "decision": "Diferencia significativa" if f_p < 0.05 else "Sin diferencia significativa",
        }
    else:
        stat, p = stats.wilcoxon(abs_err_linear, abs_err_log)
        test_result = {
            "prueba": "Wilcoxon (pareada, no paramétrica por violación de normalidad)",
            "estadistico": stat,
            "p_valor": p,
            "decision": "Diferencia significativa" if p < 0.05 else "Sin diferencia significativa",
        }

    return {
        "log_model": log_model,
        "norm_linear": norm_linear,
        "norm_log": norm_log,
        "comparison": comparison,
        "test_result": test_result,
        "abs_err_linear": abs_err_linear,
        "abs_err_log": abs_err_log,
    }


def phase4_analysis(name: str, df: pd.DataFrame, linear: dict) -> dict:
    residuals = linear["residuals"]
    y = df["Esfuerzo"].values
    y_pred = linear["y_pred"]

    overestimate = np.sum(residuals < 0)
    underestimate = np.sum(residuals > 0)
    pct_over = overestimate / len(residuals) * 100
    pct_under = underestimate / len(residuals) * 100

    bias_by_size = pd.DataFrame(
        {
            "NESMA": df["NESMA"],
            "Residuo": residuals,
            "Esfuerzo_real": y,
            "Esfuerzo_predicho": y_pred,
        }
    )
    bias_by_size["Tamaño"] = pd.qcut(df["NESMA"], q=3, labels=["Bajo", "Medio", "Alto"])
    bias_summary = bias_by_size.groupby("Tamaño", observed=True)["Residuo"].agg(["mean", "median", "count"])

    return {
        "sobreestimacion_pct": pct_over,
        "subestimacion_pct": pct_under,
        "bias_summary": bias_summary,
        "residual_mean": residuals.mean(),
    }


def compare_datasets(results: dict) -> dict:
    """Compara rendimiento entre Dataset A y B usando Friedman sobre MAPE por fold simulado."""
    errors_a = results["429"]["phase3"]["abs_err_linear"]
    errors_b = results["45"]["phase3"]["abs_err_linear"]

    # Friedman requiere mismo número de observaciones; usamos muestreo o comparación global
    # Comparamos distribuciones de errores absolutos con Mann-Whitney (datasets independientes)
    stat, p = stats.mannwhitneyu(errors_a, errors_b, alternative="two-sided")
    return {
        "prueba": "Mann-Whitney U (errores absolutos lineales entre datasets)",
        "estadistico": stat,
        "p_valor": p,
        "decision": "Diferencia significativa entre datasets" if p < 0.05 else "Sin diferencia significativa",
    }


def build_report_summary(results: dict, dataset_comparison: dict) -> str:
    lines = ["# Resumen de Resultados - Proyecto Final\n"]
    for slug, data in results.items():
        name = data["name"]
        eda = data["phase1"]
        reg = data["phase2"]
        ev = data["phase3"]
        crit = data["phase4"]

        lines.append(f"## {name}\n")
        lines.append(f"- Correlación de Pearson: r = {eda['pearson_r']:.4f} (p = {eda['pearson_p']:.2e})")
        lines.append(f"- Correlacion de Spearman: r = {eda['spearman_r']:.4f} (p = {eda['spearman_p']:.2e})")
        lines.append(
            f"- Regresión lineal: Esfuerzo = {reg['intercept']:.4f} + {reg['slope']:.4f}·NESMA, R² = {reg['r2']:.4f}"
        )
        lines.append(f"- RMSE: {reg['rmse']:.2f}, MAPE: {reg['mape']:.2f}%")
        lines.append(f"- Prueba comparación modelos: {ev['test_result']['prueba']}, p = {ev['test_result']['p_valor']:.4f}")
        lines.append(f"- Sesgo: {crit['subestimacion_pct']:.1f}% subestimación, {crit['sobreestimacion_pct']:.1f}% sobreestimación")
        lines.append("")

    lines.append("## Comparación entre datasets\n")
    lines.append(f"- {dataset_comparison['prueba']}")
    lines.append(f"- p-valor: {dataset_comparison['p_valor']:.4e}")
    lines.append(f"- Decisión: {dataset_comparison['decision']}\n")

    lines.append("## Conclusiones (borrador para el reporte PDF)\n")
    lines.append(
        "Ambos conjuntos muestran correlación positiva entre tamaño NESMA y esfuerzo. "
        "La regresión lineal simple captura la tendencia general, aunque los residuos "
        "presentan desviaciones que deben interpretarse con las pruebas de normalidad. "
        "Se recomienda validar el modelo con datos del mismo dominio y considerar "
        "transformaciones (log-lineal) cuando el MAPE mejore de forma significativa."
    )
    return "\n".join(lines)


def main() -> None:
    setup_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    all_results: dict = {}

    for name, path in DATASETS.items():
        slug = "429" if "429" in name else "45"
        df = load_data(path)

        phase1 = phase1_eda(name, df, slug)
        phase2 = phase2_regression(name, df, slug)
        phase3 = phase3_evaluation(name, df, slug, phase2)
        phase4 = phase4_analysis(name, df, phase2)

        all_results[slug] = {
            "name": name,
            "df": df,
            "phase1": phase1,
            "phase2": phase2,
            "phase3": phase3,
            "phase4": phase4,
        }

        print(f"\n{'='*60}\n{name}\n{'='*60}")
        print("\n--- Fase I: Estadísticos descriptivos ---")
        print(phase1["stats"].to_string(index=False))
        print(f"\nPearson r = {phase1['pearson_r']:.4f}, p = {phase1['pearson_p']:.2e}")
        print(f"Spearman r = {phase1['spearman_r']:.4f}, p = {phase1['spearman_p']:.2e}")

        print("\n--- Fase II: Regresión lineal ---")
        print(f"Esfuerzo = {phase2['intercept']:.4f} + {phase2['slope']:.4f} * NESMA")
        print(f"R² = {phase2['r2']:.4f}, RMSE = {phase2['rmse']:.2f}, MAPE = {phase2['mape']:.2f}%")

        print("\n--- Fase III: Normalidad y comparación ---")
        print(phase3["norm_linear"].to_string(index=False))
        print("\nComparación modelos:")
        print(phase3["comparison"].to_string(index=False))
        print(f"\n{phase3['test_result']}")

        print("\n--- Fase IV: Análisis crítico ---")
        print(f"Subestimación: {phase4['subestimacion_pct']:.1f}% | Sobreestimación: {phase4['sobreestimacion_pct']:.1f}%")
        print(f"Media de residuos: {phase4['residual_mean']:.2f}")
        print(phase4["bias_summary"])

    dataset_cmp = compare_datasets(all_results)
    print("\n--- Comparación entre datasets ---")
    print(dataset_cmp)

    summary = build_report_summary(all_results, dataset_cmp)
    (ROOT / "outputs" / "RESUMEN_RESULTADOS.md").write_text(summary, encoding="utf-8")

    serializable = {
        slug: {
            "name": r["name"],
            "pearson_r": r["phase1"]["pearson_r"],
            "r2": r["phase2"]["r2"],
            "equation": f"{r['phase2']['intercept']:.4f} + {r['phase2']['slope']:.4f}*NESMA",
            "rmse": r["phase2"]["rmse"],
            "mape": r["phase2"]["mape"],
            "test_result": r["phase3"]["test_result"],
        }
        for slug, r in all_results.items()
    }
    serializable["dataset_comparison"] = dataset_cmp
    (ROOT / "outputs" / "resultados.json").write_text(
        json.dumps(serializable, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"\nFiguras guardadas en: {FIG_DIR}")
    print(f"Tablas guardadas en: {TABLE_DIR}")
    print("Resumen: outputs/RESUMEN_RESULTADOS.md")


if __name__ == "__main__":
    main()
