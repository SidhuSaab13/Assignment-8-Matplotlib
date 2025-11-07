"""Generate Matplotlib visualizations for the Fisher Iris and loan datasets."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
MPLCONFIG_DIR = ROOT_DIR / ".matplotlib_cache"
MPLCONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(MPLCONFIG_DIR)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter
from sklearn.datasets import load_iris

FIGURES_DIR = ROOT_DIR / "figures"
DATA_DIR = ROOT_DIR / "data"
LOAN_DATASET = DATA_DIR / "loan_portfolio.csv"

plt.style.use("seaborn-v0_8-deep")


def _ensure_output_dir(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _save_figure(fig: plt.Figure, filename: str, directory: Path) -> Path:
    path = directory / filename
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


@dataclass
class IrisVisualizer:
    """Create Matplotlib charts to compare Iris species."""

    output_dir: Path
    df: pd.DataFrame | None = None

    def load_data(self) -> None:
        iris_bundle = load_iris(as_frame=True)
        df = iris_bundle.frame.rename(columns=lambda c: c.replace(" (cm)", "").replace(" ", "_"))
        df = df.rename(columns={"target": "species"})
        df["species"] = df["species"].map(dict(enumerate(iris_bundle.target_names)))
        self.df = df

    def create_all(self) -> None:
        if self.df is None:
            raise ValueError("Call load_data() before creating plots.")
        self.plot_sepal_vs_petal()
        self.plot_feature_boxplots()
        self.plot_mean_feature_bars()

    def plot_sepal_vs_petal(self) -> Path:
        df = self._require_df()
        fig, ax = plt.subplots(figsize=(8, 6))
        colors = {
            species: color for species, color in zip(sorted(df["species"].unique()), plt.rcParams["axes.prop_cycle"].by_key()["color"])
        }
        for species, subset in df.groupby("species"):
            ax.scatter(
                subset["sepal_length"],
                subset["petal_length"],
                label=species.title(),
                c=colors[species],
                s=subset["petal_width"] * 80,
                alpha=0.75,
                edgecolor="black",
                linewidth=0.4,
            )
        ax.set_xlabel("Sepal length (cm)")
        ax.set_ylabel("Petal length (cm)")
        ax.set_title("Iris sepal vs. petal measurements")
        ax.legend(title="Species", frameon=True)
        ax.grid(True, linestyle="--", alpha=0.4)
        return _save_figure(fig, "iris_sepal_vs_petal.png", self.output_dir)

    def plot_feature_boxplots(self) -> Path:
        df = self._require_df()
        features = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
        fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharey=False)
        axes = axes.flatten()
        palette = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        species = sorted(df["species"].unique())
        for ax, feature in zip(axes, features):
            data = [df[df["species"] == name][feature] for name in species]
            box = ax.boxplot(
                data,
                tick_labels=[name.title() for name in species],
                patch_artist=True,
                widths=0.6,
            )
            for patch, color in zip(box["boxes"], palette):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
            ax.set_ylabel(feature.replace("_", " ").title())
            ax.grid(True, axis="y", linestyle=":", alpha=0.5)
        fig.suptitle("Distribution of Iris measurements by species", fontsize=14)
        fig.tight_layout()
        return _save_figure(fig, "iris_feature_boxplots.png", self.output_dir)

    def plot_mean_feature_bars(self) -> Path:
        df = self._require_df()
        features = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
        means = df.groupby("species")[features].mean().reindex(sorted(df["species"].unique()))
        fig, ax = plt.subplots(figsize=(10, 6))
        x = range(len(means))
        width = 0.18
        offsets = [-1.5, -0.5, 0.5, 1.5]
        for feature, offset in zip(features, offsets):
            ax.bar(
                [pos + offset * width for pos in x],
                means[feature],
                width=width,
                label=feature.replace("_", " ").title(),
            )
        ax.set_xticks(list(x))
        ax.set_xticklabels([species.title() for species in means.index])
        ax.set_ylabel("Centimeters")
        ax.set_title("Average Iris measurements by species")
        ax.legend(ncol=2, frameon=True)
        ax.grid(True, axis="y", linestyle=":", alpha=0.5)
        return _save_figure(fig, "iris_mean_measurements.png", self.output_dir)

    def _require_df(self) -> pd.DataFrame:
        if self.df is None:
            raise ValueError("Data has not been loaded.")
        return self.df


@dataclass
class LoanVisualizer:
    """Visualize insights from the loan application dataset."""

    csv_path: Path
    output_dir: Path
    df: pd.DataFrame | None = None

    def load_data(self) -> None:
        df = pd.read_csv(self.csv_path)
        df["customer_income"] = pd.to_numeric(df["customer_income"], errors="coerce")
        df["LoanAmount"] = (
            df["loan_amnt"]
            .astype(str)
            .str.replace("£", "", regex=False)
            .str.replace(",", "", regex=False)
        )
        df["LoanAmount"] = pd.to_numeric(df["LoanAmount"], errors="coerce")
        df["loan_int_rate"] = pd.to_numeric(df["loan_int_rate"], errors="coerce")
        status_map = {"DEFAULT": "Defaulted", "NO DEFAULT": "On Track"}
        df["Loan_Status_Label"] = df["Current_loan_status"].str.strip().map(status_map).fillna("Unknown")
        df["IncomeToLoan"] = df["customer_income"] / df["LoanAmount"].replace(0, pd.NA)
        df["cred_hist_length"] = pd.to_numeric(df["cred_hist_length"], errors="coerce")
        self.df = df

    def create_all(self) -> None:
        if self.df is None:
            raise ValueError("Call load_data() before creating plots.")
        self.plot_status_by_intent()
        self.plot_income_vs_loan()
        self.plot_interest_rate_by_grade()

    def plot_status_by_intent(self) -> Path:
        df = self._require_df()
        base = (
            df.dropna(subset=["loan_intent"])
            .groupby(["loan_intent", "Loan_Status_Label"])
            .size()
            .unstack(fill_value=0)
        )
        default_ratio = base.get("Defaulted", 0) / base.sum(axis=1)
        counts = base.loc[default_ratio.sort_values(ascending=False).index]
        ratios = counts.div(counts.sum(axis=1), axis=0)
        fig, ax = plt.subplots(figsize=(9, 6))
        column_order = [col for col in ["On Track", "Defaulted", "Unknown"] if col in ratios.columns]
        color_map = {"On Track": "#4c72b0", "Defaulted": "#dd8452", "Unknown": "#937860"}
        ratios[column_order].plot(
            kind="bar",
            stacked=True,
            color=[color_map[col] for col in column_order],
            ax=ax,
        )
        ax.set_ylabel("Share of loans")
        ax.set_xlabel("Loan intent")
        ax.set_title("Default rate by loan intent")
        ax.legend(loc="upper right", title="Status")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.0%}"))
        ax.grid(True, axis="y", linestyle=":", alpha=0.5)
        fig.tight_layout()
        return _save_figure(fig, "loan_status_by_intent.png", self.output_dir)

    def plot_income_vs_loan(self) -> Path:
        df = self._require_df()
        subset = df.dropna(subset=["customer_income", "LoanAmount", "Loan_Status_Label"])
        fig, ax = plt.subplots(figsize=(9, 6))
        colors = {"On Track": "#2ca02c", "Defaulted": "#c44e52", "Unknown": "#79706e"}
        for status, group in subset.groupby("Loan_Status_Label"):
            ax.scatter(
                group["customer_income"],
                group["LoanAmount"],
                c=colors.get(status, "#79706e"),
                label=status,
                alpha=0.6,
                s=(group["cred_hist_length"].fillna(0) + 1) * 6,
                edgecolor="black",
                linewidth=0.2,
            )
        currency_formatter = FuncFormatter(lambda value, _: f"£{value/1000:,.0f}k")
        ax.xaxis.set_major_formatter(currency_formatter)
        ax.yaxis.set_major_formatter(currency_formatter)
        ax.set_xlabel("Annual income")
        ax.set_ylabel("Requested loan amount")
        ax.set_title("Loan outcomes by income and requested amount")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(title="Status")
        fig.tight_layout()
        return _save_figure(fig, "loan_income_vs_amount.png", self.output_dir)

    def plot_interest_rate_by_grade(self) -> Path:
        df = self._require_df()
        clean = df.dropna(subset=["loan_grade", "loan_int_rate"])
        grades = sorted(clean["loan_grade"].unique())
        data = [clean[clean["loan_grade"] == grade]["loan_int_rate"] for grade in grades]
        fig, ax = plt.subplots(figsize=(9, 6))
        box = ax.boxplot(data, tick_labels=grades, patch_artist=True, widths=0.65)
        palette = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        repeats = (len(box["boxes"]) // len(palette)) + 1
        extended_palette = (palette * repeats)[: len(box["boxes"])]
        for patch, color in zip(box["boxes"], extended_palette):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        ax.set_xlabel("Loan grade")
        ax.set_ylabel("Interest rate (%)")
        ax.set_title("Interest rate distribution by grade")
        ax.grid(True, axis="y", linestyle=":", alpha=0.5)
        fig.tight_layout()
        return _save_figure(fig, "loan_interest_rate_by_grade.png", self.output_dir)

    def _require_df(self) -> pd.DataFrame:
        if self.df is None:
            raise ValueError("Data has not been loaded.")
        return self.df


def main() -> None:
    _ensure_output_dir(FIGURES_DIR)
    iris_vis = IrisVisualizer(output_dir=FIGURES_DIR)
    iris_vis.load_data()
    iris_vis.create_all()

    loan_vis = LoanVisualizer(csv_path=LOAN_DATASET, output_dir=FIGURES_DIR)
    loan_vis.load_data()
    loan_vis.create_all()


if __name__ == "__main__":
    main()
