import pandas as pd
from pathlib import Path
from itertools import combinations

# ============================================================
# MILESTONE 7: RANKING ANALYSIS AND CROSSOVER DETECTION
# ============================================================

INPUT_FILE = Path("milestone5_results/test_set_results.csv")
OUTPUT_DIR = Path("milestone7_results")
OUTPUT_DIR.mkdir(exist_ok=True)

MODELS = ["dinov2", "plasmovision", "resnet18", "small_cnn"]
DATASETS = ["nih", "bbbc041"]

# Descending order: full label budget to minimum label budget
FRACTIONS = [1.00, 0.25, 0.10, 0.02]
SEEDS = [42, 43]

MODEL_NAMES = {
    "dinov2": "DINOv2",
    "plasmovision": "PlasmoVision",
    "resnet18": "ResNet-18",
    "small_cnn": "Small CNN"
}

# ------------------------------------------------------------
# 1. LOAD AND VALIDATE DATA
# ------------------------------------------------------------

df = pd.read_csv(INPUT_FILE)

required = {
    "model", "dataset", "fraction", "seed",
    "test_balanced_acc", "test_mcc"
}

missing = required - set(df.columns)
if missing:
    raise ValueError(f"Missing columns: {missing}")

df["fraction"] = pd.to_numeric(df["fraction"])
df["seed"] = pd.to_numeric(df["seed"])
df["test_balanced_acc"] = pd.to_numeric(df["test_balanced_acc"])

if len(df) != 64:
    raise ValueError(f"Expected 64 rows, found {len(df)}")

if df.duplicated(["model", "dataset", "fraction", "seed"]).any():
    raise ValueError("Duplicate experiment combinations found.")

expected = {
    (m, d, f, s)
    for m in MODELS
    for d in DATASETS
    for f in FRACTIONS
    for s in SEEDS
}

actual = set(
    zip(df["model"], df["dataset"], df["fraction"], df["seed"])
)

if actual != expected:
    raise ValueError(
        f"Experiment combinations do not match expected design. "
        f"Missing: {expected - actual}; Extra: {actual - expected}"
    )

print("Input validation: PASSED")
print("Total results:", len(df))
print("Models:", len(MODELS))
print("Datasets:", len(DATASETS))
print("Seeds:", SEEDS)
print("Label fractions:", FRACTIONS)

# ------------------------------------------------------------
# 2. CALCULATE RANKINGS FOR EACH SEED AND THE TWO-SEED MEAN
# ------------------------------------------------------------

ranking_rows = []

for dataset in DATASETS:
    for fraction in FRACTIONS:

        subset = df[
            (df["dataset"] == dataset) &
            (df["fraction"] == fraction)
        ]

        # Individual seed rankings
        for seed in SEEDS:
            seed_data = subset[subset["seed"] == seed].copy()
            seed_data = seed_data.sort_values(
                "test_balanced_acc",
                ascending=False
            )

            for rank, (_, row) in enumerate(seed_data.iterrows(), start=1):
                ranking_rows.append({
                    "dataset": dataset,
                    "fraction": fraction,
                    "fraction_percent": fraction * 100,
                    "comparison": f"seed_{seed}",
                    "seed": seed,
                    "rank": rank,
                    "model": row["model"],
                    "model_name": MODEL_NAMES[row["model"]],
                    "balanced_accuracy": row["test_balanced_acc"]
                })

        # Mean across seeds
        mean_data = (
            subset.groupby("model")["test_balanced_acc"]
            .mean()
            .reset_index()
            .sort_values("test_balanced_acc", ascending=False)
        )

        for rank, (_, row) in enumerate(mean_data.iterrows(), start=1):
            ranking_rows.append({
                "dataset": dataset,
                "fraction": fraction,
                "fraction_percent": fraction * 100,
                "comparison": "mean_seeds",
                "seed": "42_and_43",
                "rank": rank,
                "model": row["model"],
                "model_name": MODEL_NAMES[row["model"]],
                "balanced_accuracy": row["test_balanced_acc"]
            })

rankings = pd.DataFrame(ranking_rows)

rankings.to_csv(
    OUTPUT_DIR / "model_rankings_by_fraction.csv",
    index=False
)

# ------------------------------------------------------------
# 3. DETECT PAIRWISE RANKING CROSSOVERS
# ------------------------------------------------------------

crossover_rows = []

for dataset in DATASETS:

    for comparison in ["seed_42", "seed_43", "mean_seeds"]:

        comparison_data = rankings[
            (rankings["dataset"] == dataset) &
            (rankings["comparison"] == comparison)
        ]

        # Establish the ordering of each pair at 100% labels
        baseline = comparison_data[
            comparison_data["fraction"] == 1.00
        ].set_index("model")["balanced_accuracy"]

        for model_a, model_b in combinations(MODELS, 2):

            baseline_difference = float(
                baseline[model_a] - baseline[model_b]
            )

            baseline_winner = (
                model_a if baseline_difference > 0
                else model_b if baseline_difference < 0
                else "tie"
            )

            first_crossover = None
            crossover_details = []

            for fraction in FRACTIONS[1:]:

                current = comparison_data[
                    comparison_data["fraction"] == fraction
                ].set_index("model")["balanced_accuracy"]

                difference = float(
                    current[model_a] - current[model_b]
                )

                if baseline_difference == 0 or difference == 0:
                    status = "tie"
                elif (baseline_difference > 0 and difference < 0) or (
                    baseline_difference < 0 and difference > 0
                ):
                    status = "reversed"

                    if first_crossover is None:
                        first_crossover = fraction
                else:
                    status = "same_order"

                crossover_details.append(
                    f"{fraction * 100:g}%:{status}"
                )

            crossover_rows.append({
                "dataset": dataset,
                "comparison": comparison,
                "model_a": model_a,
                "model_b": model_b,
                "baseline_100_percent_winner": baseline_winner,
                "first_crossover_fraction": first_crossover,
                "first_crossover_percent": (
                    first_crossover * 100
                    if first_crossover is not None else None
                ),
                "fraction_comparisons": "; ".join(crossover_details),
                "crossover_detected": first_crossover is not None
            })

crossovers = pd.DataFrame(crossover_rows)

# ------------------------------------------------------------
# 4. SUMMARIZE SEED CONSISTENCY
# ------------------------------------------------------------

consistency_rows = []

for dataset in DATASETS:
    for model_a, model_b in combinations(MODELS, 2):

        seed42 = crossovers[
            (crossovers["dataset"] == dataset) &
            (crossovers["comparison"] == "seed_42") &
            (crossovers["model_a"] == model_a) &
            (crossovers["model_b"] == model_b)
        ].iloc[0]

        seed43 = crossovers[
            (crossovers["dataset"] == dataset) &
            (crossovers["comparison"] == "seed_43") &
            (crossovers["model_a"] == model_a) &
            (crossovers["model_b"] == model_b)
        ].iloc[0]

        mean_result = crossovers[
            (crossovers["dataset"] == dataset) &
            (crossovers["comparison"] == "mean_seeds") &
            (crossovers["model_a"] == model_a) &
            (crossovers["model_b"] == model_b)
        ].iloc[0]

        both_seeds = (
            bool(seed42["crossover_detected"]) and
            bool(seed43["crossover_detected"])
        )

        same_fraction = (
            both_seeds and
            seed42["first_crossover_fraction"] ==
            seed43["first_crossover_fraction"]
        )

        consistency_rows.append({
            "dataset": dataset,
            "model_a": model_a,
            "model_b": model_b,
            "mean_crossover_detected": bool(
                mean_result["crossover_detected"]
            ),
            "seed_42_crossover": bool(seed42["crossover_detected"]),
            "seed_43_crossover": bool(seed43["crossover_detected"]),
            "both_seeds_crossover": both_seeds,
            "same_crossover_fraction_both_seeds": same_fraction,
            "seed_42_first_crossover_percent":
                seed42["first_crossover_percent"],
            "seed_43_first_crossover_percent":
                seed43["first_crossover_percent"],
            "mean_first_crossover_percent":
                mean_result["first_crossover_percent"]
        })

consistency = pd.DataFrame(consistency_rows)

crossovers = crossovers.merge(
    consistency,
    on=["dataset", "model_a", "model_b"],
    how="left",
    suffixes=("", "_consistency")
)

crossovers.to_csv(
    OUTPUT_DIR / "ranking_crossovers_summary.csv",
    index=False
)

# ------------------------------------------------------------
# 5. GENERATE RESEARCH FINDINGS REPORT
# ------------------------------------------------------------

report = []

report.append("# Milestone 7: Ranking Analysis and Crossover Findings")
report.append("")
report.append("## Method")
report.append("")
report.append(
    "Models are ranked using held-out test Balanced Accuracy. "
    "Rankings are calculated independently for seeds 42 and 43, "
    "and for the mean Balanced Accuracy across both seeds."
)
report.append("")
report.append(
    "A pairwise crossover is defined as a reversal in the ordering "
    "of two models relative to their ordering at the 100% label "
    "fraction. The first tested fraction exhibiting a reversal is "
    "reported; no interpolation is performed."
)
report.append("")
report.append(
    "A seed-consistent crossover occurs when the reversal is "
    "observed independently in both seeds. The same-fraction "
    "indicator additionally checks whether both seeds first cross "
    "at the same tested fraction."
)
report.append("")

for dataset in DATASETS:
    report.append(f"## {dataset.upper()} benchmark")
    report.append("")

    mean_data = rankings[
        (rankings["dataset"] == dataset) &
        (rankings["comparison"] == "mean_seeds")
    ]

    for fraction in FRACTIONS:
        fraction_data = mean_data[
            mean_data["fraction"] == fraction
        ].sort_values("rank")

        ordered = " > ".join(
            f"{row.model_name} ({row.balanced_accuracy:.4f})"
            for row in fraction_data.itertuples()
        )

        report.append(f"### {fraction * 100:g}% label fraction")
        report.append("")
        report.append(ordered)
        report.append("")

    dataset_crossovers = consistency[
        consistency["dataset"] == dataset
    ]

    report.append("### Pairwise crossover findings")
    report.append("")

    detected = dataset_crossovers[
        dataset_crossovers["mean_crossover_detected"]
    ]

    if detected.empty:
        report.append(
            "No pairwise crossovers were detected in the two-seed "
            "mean rankings relative to the 100% baseline."
        )
    else:
        for row in detected.itertuples():
            seed42_fraction = (
                f"{row.seed_42_first_crossover_percent:g}% labels"
                if pd.notna(row.seed_42_first_crossover_percent)
                else "no crossover"
            )
            seed43_fraction = (
                f"{row.seed_43_first_crossover_percent:g}% labels"
                if pd.notna(row.seed_43_first_crossover_percent)
                else "no crossover"
            )

            report.append(
                f"- **{MODEL_NAMES[row.model_a]} vs. "
                f"{MODEL_NAMES[row.model_b]}:** mean crossover "
                f"at {row.mean_first_crossover_percent:g}% labels; "
                f"seed 42 first crossover: {seed42_fraction}; "
                f"seed 43 first crossover: {seed43_fraction}; "
                f"both seeds show a reversal: {row.both_seeds_crossover}; "
                f"both seeds at the same fraction: "
                f"{row.same_crossover_fraction_both_seeds}."
            )

    report.append("")

report.append("## Interpretation notes")
report.append("")
report.append(
    "- Rankings describe relative performance, not necessarily "
    "statistically significant differences."
)
report.append(
    "- Small numerical differences should be interpreted with "
    "caution, especially when seed-level rankings disagree."
)
report.append(
    "- A crossover in the mean does not establish seed consistency "
    "unless it is also present in both individual seed analyses."
)
report.append(
    "- These findings use the existing held-out test results; "
    "no training or model selection was performed."
)
report.append("")

(OUTPUT_DIR / "ranking_analysis_findings.md").write_text(
    "\n".join(report),
    encoding="utf-8"
)

# ------------------------------------------------------------
# 6. PRINT SUMMARY
# ------------------------------------------------------------

print("\n========== MEAN MODEL RANKINGS ==========\n")

print(
    rankings[rankings["comparison"] == "mean_seeds"][
        ["dataset", "fraction_percent", "rank",
         "model_name", "balanced_accuracy"]
    ].to_string(index=False, formatters={
        "balanced_accuracy": "{:.4f}".format,
        "fraction_percent": "{:.0f}%".format
    })
)

print("\n========== MEAN CROSSOVERS ==========\n")

print(
    consistency.to_string(index=False)
)

print("\n========== OUTPUT FILES ==========")

for path in sorted(OUTPUT_DIR.iterdir()):
    print(f"{path} ({path.stat().st_size} bytes)")

print("\nMilestone 7 ranking analysis completed successfully.")
