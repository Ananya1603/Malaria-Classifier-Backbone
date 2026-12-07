import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ------------------------------------------------------------
# MILESTONE 6: LABEL-BUDGET CURVES AND LABEL-SUFFICIENCY POINTS
# ------------------------------------------------------------

INPUT_FILE = Path("milestone5_results/test_set_results.csv")
OUTPUT_DIR = Path("milestone6_results")
OUTPUT_DIR.mkdir(exist_ok=True)

MODEL_ORDER = ["dinov2", "plasmovision", "resnet18", "small_cnn"]
DATASET_ORDER = ["nih", "bbbc041"]
FRACTIONS = [0.02, 0.10, 0.25, 1.00]
SEEDS = [42, 43]

# 1. Load and validate the original Milestone 5 results
df = pd.read_csv(INPUT_FILE)

required_columns = {
    "model", "dataset", "fraction", "seed",
    "test_balanced_acc", "test_mcc"
}

missing = required_columns - set(df.columns)
if missing:
    raise ValueError(f"Missing columns: {missing}")

df["fraction"] = pd.to_numeric(df["fraction"])
df["seed"] = pd.to_numeric(df["seed"])
df["test_balanced_acc"] = pd.to_numeric(df["test_balanced_acc"])

if len(df) != 64:
    raise ValueError(f"Expected 64 rows, found {len(df)}")

if df.duplicated(["model", "dataset", "fraction", "seed"]).any():
    raise ValueError("Duplicate model/dataset/fraction/seed combinations found.")

expected_combinations = 4 * 2 * 4 * 2
if len(df) != expected_combinations:
    raise ValueError("Unexpected number of experiment combinations.")

print("Milestone 5 input validation: PASSED")
print(f"Rows loaded: {len(df)}")

# 2. Calculate mean and standard deviation across the two seeds
grouped = (
    df.groupby(["model", "dataset", "fraction"])["test_balanced_acc"]
    .agg(mean_balanced_acc="mean", std_balanced_acc="std")
    .reset_index()
)

grouped["std_balanced_acc"] = grouped["std_balanced_acc"].fillna(0)

grouped.to_csv(
    OUTPUT_DIR / "mean_balanced_accuracy_by_fraction.csv",
    index=False
)

# 3. Calculate each model's label-sufficiency point
summary_rows = []

for dataset in DATASET_ORDER:
    for model in MODEL_ORDER:
        subset = grouped[
            (grouped["dataset"] == dataset) &
            (grouped["model"] == model)
        ].sort_values("fraction")

        if len(subset) != 4:
            raise ValueError(
                f"Expected 4 fractions for {model} on {dataset}, "
                f"found {len(subset)}"
            )

        baseline_row = subset[subset["fraction"] == 1.0]

        if len(baseline_row) != 1:
            raise ValueError(f"Missing 100% baseline for {model} on {dataset}")

        baseline = float(baseline_row.iloc[0]["mean_balanced_acc"])
        threshold = 0.95 * baseline

        qualifying = subset[
            subset["mean_balanced_acc"] >= threshold
        ]

        if qualifying.empty:
            raise ValueError(
                f"No tested fraction reached the threshold for {model} on {dataset}"
            )

        first = qualifying.iloc[0]

        summary_rows.append({
            "dataset": dataset,
            "model": model,
            "baseline_100_percent_mean_BA": baseline,
            "threshold_95_percent": threshold,
            "label_sufficiency_fraction": float(first["fraction"]),
            "label_sufficiency_percent": float(first["fraction"] * 100),
            "BA_at_sufficiency_point": float(first["mean_balanced_acc"])
        })

summary = pd.DataFrame(summary_rows)
summary.to_csv(
    OUTPUT_DIR / "label_sufficiency_summary.csv",
    index=False
)

# 4. Generate one graph for each dataset
display_names = {
    "dinov2": "DINOv2",
    "plasmovision": "PlasmoVision",
    "resnet18": "ResNet-18",
    "small_cnn": "Small CNN"
}

for dataset in DATASET_ORDER:
    fig, ax = plt.subplots(figsize=(10, 6))

    for model in MODEL_ORDER:
        subset = grouped[
            (grouped["dataset"] == dataset) &
            (grouped["model"] == model)
        ].sort_values("fraction")

        x = subset["fraction"].to_numpy() * 100
        y = subset["mean_balanced_acc"].to_numpy()
        errors = subset["std_balanced_acc"].to_numpy()

        line, = ax.plot(
            x, y,
            marker="o",
            linewidth=2,
            markersize=6,
            label=display_names[model]
        )

        ax.errorbar(
            x, y,
            yerr=errors,
            fmt="none",
            capsize=4,
            color=line.get_color()
        )

        suff = summary[
            (summary["dataset"] == dataset) &
            (summary["model"] == model)
        ].iloc[0]

        suff_x = suff["label_sufficiency_percent"]
        suff_y = suff["BA_at_sufficiency_point"]

        ax.scatter(
            suff_x, suff_y,
            marker="*",
            s=180,
            color=line.get_color(),
            edgecolors="black",
            linewidths=0.6,
            zorder=5
        )

    ax.set_xscale("log")
    ax.set_xticks([2, 10, 25, 100])
    ax.set_xticklabels(["2%", "10%", "25%", "100%"])

    ax.set_xlabel("Label Fraction", fontsize=12)
    ax.set_ylabel("Test Balanced Accuracy", fontsize=12)
    ax.set_title(
        f"Balanced Accuracy vs. Label Fraction - {dataset.upper()}",
        fontsize=14
    )

    ax.grid(True, alpha=0.3)
    ax.legend(title="Method")
    ax.set_ylim(0, 1.05)

    fig.tight_layout()
    output_file = OUTPUT_DIR / f"{dataset}_label_budget_curve.png"
    fig.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Graph saved: {output_file}")

# 5. Print the label-sufficiency results
print("\n========== LABEL-SUFFICIENCY RESULTS ==========\n")

print(
    summary.to_string(
        index=False,
        formatters={
            "baseline_100_percent_mean_BA": "{:.4f}".format,
            "threshold_95_percent": "{:.4f}".format,
            "label_sufficiency_percent": "{:.0f}%".format,
            "BA_at_sufficiency_point": "{:.4f}".format
        }
    )
)

print("\n========== OUTPUT FILES ==========")
for path in sorted(OUTPUT_DIR.iterdir()):
    print(path)

print("\nMilestone 6 analysis completed successfully.")
