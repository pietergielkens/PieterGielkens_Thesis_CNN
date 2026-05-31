from pathlib import Path
import re
import pandas as pd
import matplotlib.pyplot as plt


# === Set your paths here ===
TXT_1 = Path(r"C:\MasterThesis\MachineLearning\ML_CNN_outputs_run6_SuspCellMask_noMaxCap_v0\cleaned_epochs_1_61.txt")
TXT_2 = Path(r"C:\MasterThesis\MachineLearning\ML_CNN_outputs_Check_Patience_v1\cleaned_epochs_1_344.txt")

FIG_DIR = Path(r"C:\MasterThesis\MachineLearning\ML_CNN_outputs_Check_Patience_v1")
FIG_DIR.mkdir(parents=True, exist_ok=True)


def read_cleaned_training_log(txt_path: Path) -> pd.DataFrame:
    """
    Reads cleaned training log lines like:
    Epoch 22:loss: 0.0019 - mse: 0.0019 - val_loss: 0.0021 - val_mse: 0.0021

    Returns a DataFrame with:
    epoch, loss, val_loss
    """

    pattern = re.compile(
        r"Epoch\s+(\d+):"
        r"loss:\s+([0-9.eE+-]+)"
        r".*?"
        r"val_loss:\s+([0-9.eE+-]+)"
    )

    rows = []

    with open(txt_path, "r", encoding="utf-8") as file:
        for line in file:
            match = pattern.search(line)
            if match:
                epoch = int(match.group(1))
                loss = float(match.group(2))
                val_loss = float(match.group(3))

                rows.append({
                    "epoch": epoch,
                    "loss": loss,
                    "val_loss": val_loss
                })

    if not rows:
        raise ValueError(f"No valid epoch lines found in: {txt_path}")

    return pd.DataFrame(rows)


# === Read both files ===
history_1 = read_cleaned_training_log(TXT_1)
history_2 = read_cleaned_training_log(TXT_2)


# === Plot comparison ===
plt.figure(figsize=(7, 5))

plt.plot(
    history_1["epoch"],
    history_1["loss"],
    linewidth=3,
    label="train - default"
)

plt.plot(
    history_1["epoch"],
    history_1["val_loss"],
    linewidth=3,
    label="val - default"
)

plt.plot(
    history_2["epoch"],
    history_2["loss"],
    #linestyle="dashdot",
    linewidth=1,
    label="train - extended"
)

plt.plot(
    history_2["epoch"],
    history_2["val_loss"],
    #linestyle="dashdot",
    linewidth=1,
    label="val - extended"
)

plt.xlabel("Epoch")
plt.ylabel("Loss (MSE)")
plt.legend()
plt.tight_layout()

plt.savefig(FIG_DIR / "training_history_comparison.png", dpi=300)
plt.close()

print("Saved graph to:", FIG_DIR / "training_history_comparison.png")