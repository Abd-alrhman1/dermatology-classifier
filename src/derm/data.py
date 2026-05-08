"""
HAM10000 dataset loader with patient-level stratified splits.

Why patient-level splits matter
-------------------------------
HAM10000 contains multiple lesion images per patient (lesion_id often appears
multiple times — same lesion photographed from different angles, or follow-up
visits). Random row-level splitting causes data leakage: the same lesion appears
in train AND test, inflating accuracy.

We split by ``lesion_id`` so the same lesion never appears in two splits. This is
the same protocol the original ISIC challenge used and what every honest
benchmark uses.

Why stratified
--------------
Class distribution is wildly imbalanced (Melanocytic nevi = 67% of data, vasc =
1.4%). Random splits can produce val/test sets where rare classes have <10
examples, making evaluation unreliable. Stratified splitting on the dominant
class label per lesion preserves class proportions across splits.

Augmentations
-------------
For dermatoscopic images we use:
- horizontal/vertical flip (lesions have no canonical orientation)
- rotation up to 90 degrees (same reason)
- color jitter (different cameras, lighting)
- random crop with resize (helps generalization)

We deliberately AVOID:
- aggressive color shifts (color carries diagnostic information)
- elastic deformation (changes lesion boundaries — clinically meaningful)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

# Class names in the canonical HAM10000 order
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
CLASS_DESCRIPTIONS = {
    "akiec": "Actinic keratoses and intraepithelial carcinoma",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis-like lesions",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic nevi",
    "vasc": "Vascular lesions",
}
# The clinically dangerous class — what we care most about catching
DANGEROUS_CLASS = "mel"


@dataclass
class DatasetSplits:
    """Container for train/val/test dataframes."""
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame

    def summary(self) -> str:
        lines = []
        for name, df in [("train", self.train), ("val", self.val), ("test", self.test)]:
            n = len(df)
            mel_pct = 100 * (df["dx"] == "mel").mean() if n > 0 else 0
            lines.append(f"  {name:5s}: {n:5d} images | {mel_pct:.1f}% melanoma")
        return "\n".join(lines)


def load_metadata(metadata_csv: str | Path) -> pd.DataFrame:
    """Load HAM10000_metadata.csv and validate required columns."""
    df = pd.read_csv(metadata_csv)
    required = {"lesion_id", "image_id", "dx", "age", "sex", "localization"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"metadata is missing required columns: {missing}")
    df["dx"] = df["dx"].astype("category")
    df["sex"] = df["sex"].fillna("unknown")
    df["localization"] = df["localization"].fillna("unknown")
    return df


def make_splits(
    metadata: pd.DataFrame,
    *,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42,
) -> DatasetSplits:
    """Create patient-level stratified splits.

    Strategy:
      1. For each lesion_id, take the first row's class label as the lesion's
         class (lesion_ids almost always have one consistent class anyway).
      2. Stratify lesion_ids by class.
      3. Split lesion_ids into train/val/test.
      4. Materialize back to image-level dataframes.

    This guarantees no lesion appears in two splits.
    """
    if not (0 < val_frac < 1 and 0 < test_frac < 1 and val_frac + test_frac < 1):
        raise ValueError("val_frac and test_frac must be positive and sum to <1")

    lesion_class = (
        metadata.groupby("lesion_id", observed=True)["dx"].first().reset_index()
    )

    rng = np.random.default_rng(seed)
    train_ids: list[str] = []
    val_ids: list[str] = []
    test_ids: list[str] = []

    for cls, group in lesion_class.groupby("dx", observed=True):
        ids = np.asarray(group["lesion_id"].values).copy()
        rng.shuffle(ids)
        n = len(ids)
        n_test = max(1, int(round(test_frac * n)))
        n_val = max(1, int(round(val_frac * n)))
        test_ids.extend(ids[:n_test])
        val_ids.extend(ids[n_test:n_test + n_val])
        train_ids.extend(ids[n_test + n_val:])

    test_set = set(test_ids)
    val_set = set(val_ids)

    train_df = metadata[~metadata["lesion_id"].isin(test_set | val_set)].reset_index(drop=True)
    val_df = metadata[metadata["lesion_id"].isin(val_set)].reset_index(drop=True)
    test_df = metadata[metadata["lesion_id"].isin(test_set)].reset_index(drop=True)

    return DatasetSplits(train=train_df, val=val_df, test=test_df)


def class_weights(train_df: pd.DataFrame, classes: list[str] = CLASSES) -> np.ndarray:
    """Compute inverse-frequency class weights for the loss function.

    weight[c] = N_total / (n_classes * N_class_c)

    This is what sklearn's ``compute_class_weight(class_weight="balanced")``
    produces — well-tested, defensible, easy to explain in interviews.
    """
    counts = np.array([(train_df["dx"] == c).sum() for c in classes], dtype=np.float64)
    if (counts == 0).any():
        zero_classes = [c for c, n in zip(classes, counts) if n == 0]
        raise ValueError(
            f"Classes {zero_classes} have 0 training samples — split too small"
        )
    n_total = counts.sum()
    n_classes = len(classes)
    return n_total / (n_classes * counts)


# ---------------------------------------------------------------------------
# Optional torch.utils.data wrapper. Only imported when torch is available so
# the module is importable in CI without a heavy install.
# ---------------------------------------------------------------------------

def make_torch_dataset(
    df: pd.DataFrame,
    image_dir: str | Path,
    *,
    image_size: int = 224,
    split: Literal["train", "val", "test"] = "train",
):
    """Build a torch Dataset from a metadata DataFrame.

    Imported lazily so the module can be imported without torch installed.
    """
    import torch
    from torch.utils.data import Dataset
    from torchvision import transforms
    from PIL import Image

    image_dir = Path(image_dir)

    if split == "train":
        tfm = transforms.Compose([
            transforms.Resize((image_size + 32, image_size + 32)),
            transforms.RandomCrop(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(90),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    else:
        tfm = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    label_map = {c: i for i, c in enumerate(CLASSES)}

    class HAM10000Dataset(Dataset):
        def __init__(self, dataframe, image_dir, transform):
            self.df = dataframe.reset_index(drop=True)
            self.image_dir = image_dir
            self.transform = transform

        def __len__(self):
            return len(self.df)

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            # HAM10000 images live across two folders typically
            for sub in ["HAM10000_images_part_1", "HAM10000_images_part_2", "."]:
                p = self.image_dir / sub / f"{row['image_id']}.jpg"
                if p.exists():
                    image = Image.open(p).convert("RGB")
                    break
            else:
                raise FileNotFoundError(f"image not found for {row['image_id']}")
            image = self.transform(image)
            label = label_map[row["dx"]]
            return image, label, row["image_id"]

    return HAM10000Dataset(df, image_dir, tfm)
