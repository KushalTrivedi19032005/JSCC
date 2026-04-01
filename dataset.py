"""
Dataset utilities for the JSCC model.

Training : Flickr2K   (2,650 high-quality 2K images)
Testing  : DIV2K      (images 0801-0900, i.e. 100 images from the validation set)

When τ > 1 the loader also produces a low-resolution input via
bicubic down-sampling so the decoder can perform super-resolution.
"""

import os
import random
import zipfile
from io import BytesIO
from pathlib import Path, PurePosixPath
from typing import Tuple

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

import config as cfg


# ────────────────────────── Helpers ─────────────────────────────────────

_IMG_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _sorted_image_entries(root: str):
    """Return sorted image entries from a directory or zip archive."""
    root_path = Path(root)
    entries = []

    if root_path.is_dir():
        for fname in sorted(os.listdir(root_path)):
            full_path = root_path / fname
            if full_path.is_file() and full_path.suffix.lower() in _IMG_EXTENSIONS:
                entries.append(("file", str(full_path)))
        return entries

    if root_path.is_file() and root_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(root_path) as zf:
            for name in sorted(zf.namelist()):
                suffix = PurePosixPath(name).suffix.lower()
                if suffix in _IMG_EXTENSIONS:
                    entries.append(("zip", str(root_path), name))
        return entries

    raise FileNotFoundError(
        f"{root} is neither an image directory nor a zip archive."
    )


def _entry_name(entry) -> str:
    if entry[0] == "file":
        return Path(entry[1]).name
    return PurePosixPath(entry[2]).name


def _open_image(entry, zip_handle_cache: dict) -> Image.Image:
    if entry[0] == "file":
        return Image.open(entry[1]).convert("RGB")

    zip_path = entry[1]
    member = entry[2]
    if zip_path not in zip_handle_cache:
        zip_handle_cache[zip_path] = zipfile.ZipFile(zip_path)
    data = zip_handle_cache[zip_path].read(member)
    return Image.open(BytesIO(data)).convert("RGB")


# ────────────────────────── Flickr2K Training Set ──────────────────────

class Flickr2KDataset(Dataset):
    """
    Training dataset.  Each sample is a randomly-cropped patch of size
    (IMG_SIZE × IMG_SIZE) with random horizontal/vertical flips.

    When τ > 1, the HR crop is kept as the target and a bicubic-downsampled
    version serves as the encoder input.
    """

    def __init__(
        self,
        root_dir: str = cfg.FLICKR2K_DIR,
        patch_size: int = cfg.IMG_SIZE,
        tau: int = cfg.TAU,
    ):
        super().__init__()
        self.entries = _sorted_image_entries(root_dir)
        if len(self.entries) == 0:
            raise FileNotFoundError(
                f"No images found in {root_dir}.  "
                "Please set FLICKR2K_DIR in config.py or via environment variable."
            )
        self.patch_size = patch_size
        self.tau = tau
        self.to_tensor = transforms.ToTensor()  # → [0, 1]
        self._zip_handle_cache = {}

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img = _open_image(self.entries[idx], self._zip_handle_cache)
        w, h = img.size
        ps = self.patch_size * self.tau  # HR patch size

        # Random crop (ensure image is large enough)
        if w < ps or h < ps:
            # Resize the short side up so we can crop
            scale = max(ps / w, ps / h) + 0.01
            img = img.resize((int(w * scale), int(h * scale)), Image.BICUBIC)
            w, h = img.size

        left = random.randint(0, w - ps)
        top = random.randint(0, h - ps)
        hr_crop = img.crop((left, top, left + ps, top + ps))

        # Random horizontal flip
        if random.random() > 0.5:
            hr_crop = hr_crop.transpose(Image.FLIP_LEFT_RIGHT)
        # Random vertical flip
        if random.random() > 0.5:
            hr_crop = hr_crop.transpose(Image.FLIP_TOP_BOTTOM)

        hr_tensor = self.to_tensor(hr_crop)  # (3, ps, ps) in [0,1]

        if self.tau > 1:
            lr_size = self.patch_size
            lr_crop = hr_crop.resize((lr_size, lr_size), Image.BICUBIC)
            lr_tensor = self.to_tensor(lr_crop)
        else:
            lr_tensor = hr_tensor

        return lr_tensor, hr_tensor


# ────────────────────────── DIV2K Test Set ─────────────────────────────

class DIV2KTestDataset(Dataset):
    """
    Test dataset – DIV2K images 0801-0900 (100 images).
    Applies a deterministic centre crop of size (IMG_SIZE * τ) for
    consistent evaluation.
    """

    def __init__(
        self,
        root_dir: str = cfg.DIV2K_DIR,
        patch_size: int = cfg.IMG_SIZE,
        tau: int = cfg.TAU,
    ):
        super().__init__()
        all_entries = _sorted_image_entries(root_dir)
        # Filter to images 0801-0900 based on filename
        self.entries = []
        for entry in all_entries:
            fname = os.path.splitext(_entry_name(entry))[0]
            # DIV2K filenames are like "0801.png" or "0801x2.png"
            num_str = "".join(c for c in fname if c.isdigit())
            if num_str:
                num = int(num_str[:4])
                if 801 <= num <= 900:
                    self.entries.append(entry)
        # If filtering returned nothing, just use all images
        if len(self.entries) == 0:
            self.entries = all_entries
        if len(self.entries) == 0:
            raise FileNotFoundError(
                f"No images found in {root_dir}.  "
                "Please set DIV2K_DIR in config.py or via environment variable."
            )

        self.patch_size = patch_size
        self.tau = tau
        self.to_tensor = transforms.ToTensor()
        self._zip_handle_cache = {}

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img = _open_image(self.entries[idx], self._zip_handle_cache)
        w, h = img.size
        ps = self.patch_size * self.tau

        # Centre crop
        if w < ps or h < ps:
            scale = max(ps / w, ps / h) + 0.01
            img = img.resize((int(w * scale), int(h * scale)), Image.BICUBIC)
            w, h = img.size

        left = (w - ps) // 2
        top = (h - ps) // 2
        hr_crop = img.crop((left, top, left + ps, top + ps))
        hr_tensor = self.to_tensor(hr_crop)

        if self.tau > 1:
            lr_size = self.patch_size
            lr_crop = hr_crop.resize((lr_size, lr_size), Image.BICUBIC)
            lr_tensor = self.to_tensor(lr_crop)
        else:
            lr_tensor = hr_tensor

        return lr_tensor, hr_tensor


# ────────────────────────── DataLoader builders ────────────────────────

def _default_num_workers() -> int:
    return 0 if os.name == "nt" else cfg.NUM_WORKERS


def get_train_loader(
    batch_size: int = cfg.BATCH_TRAIN,
    tau: int = cfg.TAU,
    num_workers: int | None = None,
) -> DataLoader:
    ds = Flickr2KDataset(patch_size=cfg.IMG_SIZE, tau=tau)
    if num_workers is None:
        num_workers = _default_num_workers()
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )


def get_test_loader(
    batch_size: int = cfg.BATCH_VAL,
    tau: int = cfg.TAU,
    num_workers: int | None = None,
) -> DataLoader:
    ds = DIV2KTestDataset(patch_size=cfg.IMG_SIZE, tau=tau)
    if num_workers is None:
        num_workers = _default_num_workers()
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
