
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

# Dataset location
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "Zenodo_dataset"
    / "Zenodo_dataset"
)

CSV_PATH = DATA_PATH / "African_planes_database.csv"

# Load dataset
df = pd.read_csv(CSV_PATH)

# Display one image from each plane category
planes = df["Plane"].unique()

fig, axes = plt.subplots(
    1, len(planes),
    figsize=(16, 5)
)

for ax, plane in zip(axes, planes):

    sample = df[df["Plane"] == plane].iloc[0]

    image_path = (
        DATA_PATH
        / sample["Center"]
        / (sample["Filename"] + ".png")
    )

    with Image.open(image_path) as img:
        ax.imshow(img.copy(), cmap="gray")

    ax.set_title(
        f"{plane}\n{sample['Center']}"
    )

    ax.axis("off")

plt.tight_layout()
plt.show()
