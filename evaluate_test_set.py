
import csv
import gc
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import balanced_accuracy_score, matthews_corrcoef

from models import build_model
from dataset import build_test_dataset


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

RESULTS_DIR = PROJECT_DIR / "milestone5_results"
RESULTS_DIR.mkdir(exist_ok=True)

CSV_PATH = RESULTS_DIR / "test_set_results.csv"

MILESTONE4_DIR = Path(
    r"C:\Users\E028.37\Desktop\Milestone 4 Results"
)

MODELS = [
    "dinov2",
    "plasmovision",
    "resnet18",
    "small_cnn"
]

DATASETS = [
    "nih",
    "bbbc041"
]

FRACTIONS = [
    1.0,
    0.25,
    0.10,
    0.02
]

SEEDS = [
    42,
    43
]

BATCH_SIZES = {
    "dinov2": 4,
    "plasmovision": 16,
    "resnet18": 16,
    "small_cnn": 64
}

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CSV_COLUMNS = [
    "model",
    "dataset",
    "fraction",
    "seed",
    "test_balanced_acc",
    "test_mcc"
]


# ============================================================
# 2. CHECKPOINT PATHS
# ============================================================

def get_checkpoint_path(model_name, dataset_name, fraction, seed):

    percentage = int(round(fraction * 100))

    if model_name == "dinov2":

        return (
            PROJECT_DIR
            / "outputs"
            / f"dinov2_{dataset_name}_fraction{percentage}_seed{seed}"
            / "final_model.pt"
        )

    elif model_name == "resnet18":

        return (
            MILESTONE4_DIR
            / "ResNet18"
            / dataset_name
            / f"fraction_{percentage}_seed_{seed}"
            / "final_checkpoint.pt"
        )

    elif model_name == "small_cnn":

        return (
            MILESTONE4_DIR
            / "Small_CNN"
            / dataset_name
            / f"fraction_{percentage}"
            / f"seed_{seed}"
            / "final_model.pt"
        )

    elif model_name == "plasmovision":

        return (
            MILESTONE4_DIR
            / "PlasmoVision_Checkpoints"
            / "plasmovision"
            / dataset_name
            / f"fraction_{percentage}"
            / f"seed_{seed}"
            / "final_checkpoint"
            / "model.safetensors"
        )

    raise ValueError(f"Unknown model: {model_name}")


# ============================================================
# 3. BUILD PLASMOVISION USING ITS SAVED CONFIGURATION
# ============================================================

def build_compatible_plasmovision(checkpoint_path):

    import json
    import torch.nn as nn

    from transformers.models.vit.configuration_vit import ViTConfig
    from transformers.models.vit.modeling_vit import ViTForImageClassification

    checkpoint_dir = checkpoint_path.parent

    with open(
        checkpoint_dir / "config.json",
        "r",
        encoding="utf-8"
    ) as file:

        config_data = json.load(file)

    config_data["num_labels"] = 1
    config_data["id2label"] = {"0": "LABEL_0"}
    config_data["label2id"] = {"LABEL_0": 0}
    config_data["problem_type"] = "regression"

    config = ViTConfig.from_dict(config_data)

    model = ViTForImageClassification(config)

    model.classifier = nn.Linear(
        model.classifier.in_features,
        1
    )

    return model


# ============================================================
# 4. LOAD CHECKPOINTS
# ============================================================

def load_checkpoint(model, model_name, checkpoint_path):

    if model_name == "dinov2":

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False
        )

        state_dict = checkpoint["model_state_dict"]

        # Convert saved DINOv2 keys to current Transformers keys.
        replacements = {
            ".attention.attention.query.": ".attention.q_proj.",
            ".attention.attention.key.": ".attention.k_proj.",
            ".attention.attention.value.": ".attention.v_proj.",
            ".attention.output.dense.": ".attention.o_proj.",
        }

        converted = {}

        for key, value in state_dict.items():

            new_key = key

            for old, new in replacements.items():
                new_key = new_key.replace(old, new)

            converted[new_key] = value

        state_dict = converted

    elif model_name == "plasmovision":

        from safetensors.torch import load_file

        state_dict = load_file(str(checkpoint_path))

        # Convert saved ViT keys to Transformers 5.17.0 keys.
        def convert_key(key):

            key = key.replace(
                "vit.encoder.layer.",
                "vit.layers."
            )

            replacements = {
                ".attention.attention.query.": ".attention.q_proj.",
                ".attention.attention.key.": ".attention.k_proj.",
                ".attention.attention.value.": ".attention.v_proj.",
                ".attention.output.dense.": ".attention.o_proj.",
                ".intermediate.dense.": ".mlp.fc1.",
                ".output.dense.": ".mlp.fc2.",
            }

            for old, new in replacements.items():
                key = key.replace(old, new)

            return key

        state_dict = {
            convert_key(key): value
            for key, value in state_dict.items()
        }

    else:

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False
        )

        state_dict = checkpoint["model_state_dict"]

    # Strict loading ensures that every expected weight matches.
    model.load_state_dict(state_dict, strict=True)


# ============================================================
# 5. EVALUATE ONE TEST DATASET
# ============================================================

def evaluate_model(model, model_name, dataset_name):

    test_dataset = build_test_dataset(
        dataset_name,
        model_name
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZES[model_name],
        shuffle=False,
        num_workers=0
    )

    model.eval()

    all_labels = []
    all_predictions = []

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(DEVICE)

            outputs = model(images)

            # Hugging Face models return an object with logits.
            if hasattr(outputs, "logits"):
                logits = outputs.logits
            else:
                logits = outputs

            probabilities = torch.sigmoid(logits)

            predictions = (
                probabilities > 0.5
            ).int()

            # PlasmoVision training convention:
            # 1 = malaria-positive, 0 = malaria-negative.
            # Convert to canonical dataset labels:
            # 0 = infected, 1 = uninfected.
            if model_name == "plasmovision":
                predictions = 1 - predictions

            all_predictions.extend(
                predictions.cpu().numpy().reshape(-1).tolist()
            )

            all_labels.extend(
                labels.cpu().numpy().reshape(-1).astype(int).tolist()
            )

    balanced_acc = balanced_accuracy_score(
        all_labels,
        all_predictions
    )

    mcc = matthews_corrcoef(
        all_labels,
        all_predictions
    )

    return balanced_acc, mcc


# ============================================================
# 6. CSV HANDLING
# ============================================================

def load_completed_runs():

    completed = set()

    if not CSV_PATH.exists():
        return completed

    with open(
        CSV_PATH,
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            completed.add((
                row["model"],
                row["dataset"],
                float(row["fraction"]),
                int(row["seed"])
            ))

    return completed


def save_result(model_name, dataset_name, fraction, seed,
                balanced_acc, mcc):

    file_exists = CSV_PATH.exists()

    with open(
        CSV_PATH,
        "a",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=CSV_COLUMNS
        )

        if not file_exists:
            writer.writeheader()

        writer.writerow({
            "model": model_name,
            "dataset": dataset_name,
            "fraction": fraction,
            "seed": seed,
            "test_balanced_acc": balanced_acc,
            "test_mcc": mcc
        })

        file.flush()


# ============================================================
# 7. VERIFY ALL CHECKPOINTS EXIST
# ============================================================

def verify_checkpoints():

    print("\n========== CHECKPOINT VERIFICATION ==========\n")

    missing = []
    total = 0

    for model_name in MODELS:

        count = 0

        for dataset_name in DATASETS:
            for fraction in FRACTIONS:
                for seed in SEEDS:

                    path = get_checkpoint_path(
                        model_name,
                        dataset_name,
                        fraction,
                        seed
                    )

                    total += 1

                    if path.exists():
                        count += 1
                    else:
                        missing.append(path)

        print(f"{model_name}: {count}/16 checkpoints found")

    print(f"\nTotal checkpoints found: {total - len(missing)}/64")

    if missing:

        print("\nMISSING CHECKPOINTS:")

        for path in missing:
            print(path)

        raise FileNotFoundError(
            "Some checkpoints are missing. Evaluation stopped."
        )

    print("\nAll 64 final checkpoints are available.")


# ============================================================
# 8. MAIN EVALUATION
# ============================================================

def main():

    print("============================================")
    print("       MILESTONE 5: TEST SET EVALUATION")
    print("============================================")

    print("\nDevice:", DEVICE)

    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    # Verify files before beginning.
    verify_checkpoints()

    # Load previous results so completed runs are skipped.
    completed = load_completed_runs()

    print("\nPreviously completed runs:", len(completed))
    print("Remaining runs:", 64 - len(completed))

    for model_name in MODELS:

        print("\n")
        print("=" * 55)
        print("STARTING MODEL:", model_name.upper())
        print("=" * 55)

        # Construct PlasmoVision from its local saved config.
        # Other models use their existing model builders.
        if model_name == "plasmovision":

            first_checkpoint = get_checkpoint_path(
                model_name,
                DATASETS[0],
                FRACTIONS[0],
                SEEDS[0]
            )

            model = build_compatible_plasmovision(
                first_checkpoint
            )

        else:

            model = build_model(model_name)

        model.to(DEVICE)

        for dataset_name in DATASETS:

            print(f"\nDataset: {dataset_name}")

            for fraction in FRACTIONS:

                for seed in SEEDS:

                    run_key = (
                        model_name,
                        dataset_name,
                        fraction,
                        seed
                    )

                    if run_key in completed:

                        print(
                            f"SKIPPING: {model_name} | "
                            f"{dataset_name} | "
                            f"{fraction} | seed {seed}"
                        )

                        continue

                    checkpoint_path = get_checkpoint_path(
                        model_name,
                        dataset_name,
                        fraction,
                        seed
                    )

                    print("\n--------------------------------------------")
                    print("Model:", model_name)
                    print("Dataset:", dataset_name)
                    print("Fraction:", fraction)
                    print("Seed:", seed)
                    print("Checkpoint:", checkpoint_path)
                    print("--------------------------------------------")

                    try:

                        load_checkpoint(
                            model,
                            model_name,
                            checkpoint_path
                        )

                        balanced_acc, mcc = evaluate_model(
                            model,
                            model_name,
                            dataset_name
                        )

                        save_result(
                            model_name,
                            dataset_name,
                            fraction,
                            seed,
                            balanced_acc,
                            mcc
                        )

                        completed.add(run_key)

                        print("\nTEST RESULTS")
                        print(
                            f"Balanced Accuracy: {balanced_acc:.6f}"
                        )
                        print(f"MCC: {mcc:.6f}")

                        print(
                            f"Completed runs: {len(completed)}/64"
                        )

                    except Exception:

                        print("\nERROR during evaluation:")
                        raise

        # Release memory before moving to the next model.
        del model
        gc.collect()

        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    print("\n============================================")
    print("       TEST EVALUATION COMPLETED")
    print("============================================")

    print("Total completed runs:", len(completed))
    print("Results saved at:")
    print(CSV_PATH)


if __name__ == "__main__":
    main()
