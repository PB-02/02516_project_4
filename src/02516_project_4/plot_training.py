"""Plot training/validation curves from outputs/train_results.json."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

h = json.load(open("outputs/train_results.json"))["history"]
ep = [r["epoch"] for r in h]
plt.rcParams.update({"font.size": 11})
fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
axes[0].plot(ep, [r["train_loss"] for r in h], marker=".", label="train")
axes[0].plot(ep, [r["val_loss"] for r in h], marker=".", label="validation")
axes[0].set_ylabel("cross-entropy loss")
for key, name in (("val_pothole_recall", "pothole recall"), ("val_pothole_precision", "pothole precision")):
    axes[1].plot(ep, [r[key] for r in h], marker=".", label=name)
for ax in axes:
    ax.set_xlabel("epoch")
    ax.legend()
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("figures/training_curves.png", dpi=150)
print("Saved figures/training_curves.png")
