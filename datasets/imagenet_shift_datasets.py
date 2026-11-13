"""ImageNet covariate-shift adapters (ImageNet-R / -A / -V2 / -C) for the testbeds.

No per-dataset training: the testbed uses an ImageNet-pretrained backbone directly,
so this only provides evaluation folds. Base in-distribution = the standard ImageNet
validation set; organic OOD = the shift variants.

KEY SUBTLETY (verify on-machine): ImageNet-R and ImageNet-A cover only 200 of the
1000 classes. Their folder wnids are remapped to the canonical 1000-class index via
the base val ImageFolder's class_to_idx (sorted-wnid order == torchvision pretrained
order). For those two folds, accuracy must be computed over the 200-class subset:
the builder returns the subset's 1000-class index list so the testbed can mask logits.
ImageNet-V2 and ImageNet-C cover all 1000 classes and need no masking.

Expected layout under DATA_ROOT/imagenet_shift (see scripts/download_uae_datasets.sh):
    imagenet-r/<wnid>/*.jpg          (200 classes)
    imagenet-a/<wnid>/*.jpg          (200 classes)
    imagenetv2-matched-frequency-format-val/<0..999>/*.jpeg
    imagenet-c/<corruption>/<severity>/<wnid>/*.JPEG   (optional, large)
Base ImageNet val (ILSVRC2012) is supplied separately via IMAGENET_VAL.
"""
import os
import numpy as np
from torchvision.datasets import ImageFolder
from torch.utils.data import Dataset


IND_CAP = 5000


class _IdxWrap(Dataset):
    """ImageFolder -> (img, canonical_1000_label, idx), remapping folder labels."""

    def __init__(self, folder_ds, folder_to_canonical, transform, num_classes=1000):
        self.ds = folder_ds
        self.map = folder_to_canonical            # folder-local class idx -> 1000-class idx
        self.transform = transform
        self.num_classes = num_classes

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        path, local_label = self.ds.samples[i]
        img = self.ds.loader(path)
        return self.transform(img), int(self.map[local_label]), i


class ImageNet(_IdxWrap):
    pass


def _canonical_wnid_to_idx(imagenet_val_dir):
    """The canonical torchvision-pretrained class order = sorted wnid order of val."""
    base = ImageFolder(imagenet_val_dir)
    return base.class_to_idx, base                # wnid -> 0..999


def build_imagenet_shift_dataset(root, imagenet_val_dir, val_transform, variant="imagenet-r"):
    """Return (ind_train=None, ind_val, ind_test, ood_val, ood_test, subset_idx).

    ind_val/ind_test are halves of base ImageNet val (in-distribution). ood_* are the
    chosen shift variant. subset_idx is None for full-1000 variants, else the list of
    1000-class indices the fold covers (mask logits to these before argmax).
    """
    wnid_to_idx, base = _canonical_wnid_to_idx(imagenet_val_dir)

    vdir = {
        "imagenet-r": os.path.join(root, "imagenet-r"),
        "imagenet-a": os.path.join(root, "imagenet-a"),
        "imagenet-v2": os.path.join(root, "imagenetv2-matched-frequency-format-val"),
    }[variant]
    fold = ImageFolder(vdir)

    if variant in ("imagenet-r", "imagenet-a"):
        # folder classes are wnids -> canonical 1000-class idx; the variant covers only these 200 classes.
        # Everything (in-distribution folds, shifted folds, classifier head) is restricted to them and labels
        # are remapped to 0..199 in sorted-canonical order, so accuracy is a 200-way accuracy (equivalent to
        # masking the logits to the subset before argmax). The testbed slices the pretrained head the same way.
        local_to_canon = {li: wnid_to_idx[wnid] for wnid, li in fold.class_to_idx.items()}
        subset_idx = sorted(local_to_canon.values())
        canon_to_sub = {c: i for i, c in enumerate(subset_idx)}
        ood_map = {li: canon_to_sub[c] for li, c in local_to_canon.items()}
        ind_map = canon_to_sub
        eligible = [j for j, (_, lab) in enumerate(base.samples) if lab in canon_to_sub]   # val images of those classes
        num_classes = len(subset_idx)
    else:
        # imagenet-v2 folders are 0..999 integer class ids already in canonical order
        subset_idx = None
        # folder names are the integer class ids, but ImageFolder indexes them lexicographically ("0","1","10",...),
        # so the folder-local index must be translated through the folder name
        ood_map = {li: int(name) for name, li in fold.class_to_idx.items()}
        ind_map = {i: i for i in range(1000)}
        eligible = list(range(len(base.samples)))
        num_classes = 1000

    # in-distribution halves of the (restricted) base val
    perm = np.random.default_rng(42).permutation(eligible)
    n = len(perm)
    # Cap each in-distribution half at IND_CAP images (a random subset of the restricted val). ImageNet-R/-A already
    # have 5,000 per half; capping ImageNet-V2's 25,000 puts all three on the same footing as the other datasets and
    # cuts the cost of the synthetic-shift sweeps (every intensity re-processes the whole ind_test fold) 5x.
    ind_val = _IdxWrap(_Subset(base, perm[: n // 2][:IND_CAP]), ind_map, val_transform, num_classes)
    ind_test = _IdxWrap(_Subset(base, perm[n // 2:][:IND_CAP]), ind_map, val_transform, num_classes)

    m = len(fold.samples)
    pv = np.random.default_rng(7).permutation(m)
    ood_val = _IdxWrap(_Subset(fold, pv[: m // 2]), ood_map, val_transform, num_classes)
    ood_test = _IdxWrap(_Subset(fold, pv[m // 2:]), ood_map, val_transform, num_classes)
    return None, ind_val, ind_test, ood_val, ood_test, subset_idx


class _Subset:
    """Lightweight index subset preserving .samples/.loader for _IdxWrap."""

    def __init__(self, folder_ds, indices):
        self.loader = folder_ds.loader
        self.samples = [folder_ds.samples[i] for i in indices]

    def __len__(self):
        return len(self.samples)
