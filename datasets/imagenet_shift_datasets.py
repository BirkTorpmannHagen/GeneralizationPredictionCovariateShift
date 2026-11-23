"""ImageNet block: in-distribution folds from ILSVRC2012 val, organic folds ImageNet-R and ImageNet-A.

No per-dataset training: the testbed uses an ImageNet-pretrained backbone (full 1000-way head). Everything is scored
by that one head, so detector scores and accuracy are comparable across folds:

  * ind_val            : IND_CAP random val images (all 1000 classes); the calibration fold (thresholds, regression)
  * ind_train          : REF_SIZE further val images, disjoint from ind_val and ind_test: the reference set the fitted
                         detectors (kNN, Mahalanobis, ViM, ReAct) are built on. It must not be ind_val: a detector
                         fitted on the images that set its own threshold flags almost every held-out image (kNN: 100%).
  * ind_test           : the other half of val, complete (25,000 images, 25 per class); held-out in-distribution fold
  * synthetic folds    : shifts of the first SHIFT_BASE images of ind_test (a subset: every intensity re-processes
                         the whole base fold, so its size sets the cost of the sweeps)
  * organic folds      : ImageNet-R (30,000 images, 200 classes) and ImageNet-A (7,500 images, 200 classes), whole
                         folds. Labels are the canonical 1000-class indices (folder wnids mapped through the sorted
                         wnid order of val == torchvision's pretrained class order). No logit masking: accuracy is
                         the 1000-way top-1 accuracy, which is lower than the usual 200-way R/A numbers.

Expected layout:
    <root>/imagenet-r/<wnid>/*.jpg
    <root>/imagenet-a/<wnid>/*.jpg
Base ImageNet val (ILSVRC2012, 1000 wnid subdirs) is supplied separately.
"""
import numpy as np
from torchvision.datasets import ImageFolder
from torch.utils.data import Dataset

IND_CAP = 5000      # ind_val size (calibration fold)
REF_SIZE = 10000    # ind_train size (detector reference set)
SHIFT_BASE = 5000   # images of ind_test that the synthetic-shift folds are built from
ORGANIC = {"ImageNet-R": "imagenet-r", "ImageNet-A": "imagenet-a"}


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


class _Subset:
    """Lightweight index subset preserving .samples/.loader for _IdxWrap."""

    def __init__(self, folder_ds, indices):
        self.loader = folder_ds.loader
        self.samples = [folder_ds.samples[i] for i in indices]

    def __len__(self):
        return len(self.samples)


def build_imagenet_dataset(root, imagenet_val_dir, val_transform):
    """Return (ind_train, ind_val, ind_test, organic) with organic = {"ImageNet-R": ds, "ImageNet-A": ds}.

    The synthetic-shift base is ind_test restricted to its first SHIFT_BASE images: ``ind_test.shift_base``."""
    base = ImageFolder(imagenet_val_dir)
    wnid_to_idx = base.class_to_idx               # sorted-wnid order == torchvision pretrained order
    perm = np.random.default_rng(42).permutation(len(base.samples))
    n = len(perm)
    identity = {i: i for i in range(1000)}
    ind_val = _IdxWrap(_Subset(base, perm[: n // 2][:IND_CAP]), identity, val_transform)
    ind_train = _IdxWrap(_Subset(base, perm[: n // 2][IND_CAP:IND_CAP + REF_SIZE]), identity, val_transform)
    ind_test = _IdxWrap(_Subset(base, perm[n // 2:]), identity, val_transform)

    organic = {}
    for name, folder in ORGANIC.items():
        fold = ImageFolder(f"{root}/{folder}")
        organic[name] = _IdxWrap(fold, {li: wnid_to_idx[w] for w, li in fold.class_to_idx.items()}, val_transform)
    ind_test.shift_base = _IdxWrap(_Subset(base, perm[n // 2:][:SHIFT_BASE]), identity, val_transform)
    return ind_train, ind_val, ind_test, organic
