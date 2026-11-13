"""Retrain the NICO classifiers on the seeded, sorted split (datasets/nico.py), NICO only.

Same recipe as classifier/train.py (ImageNet-pretrained ResNet-101 / ViT, lr 1e-3, flip/rotate augmentation,
ToTensor only: the NICO testbed does no ImageNet normalisation either), but checkpoints the best val_acc model to
    classifier_logs/<model>/NICO/checkpoints/best.ckpt
(where testbeds/nico.py loads from) and stops early once val_acc stops improving.

    python train_nico.py --models resnet vit
"""
import argparse
import warnings

warnings.filterwarnings("ignore")

from torchvision import transforms
from torch.utils.data import DataLoader
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.loggers import TensorBoardLogger

from utils import INPUT_SIZE
from datasets.nico import build_nico_dataset
from classifier.resnetclassifier import ResNetClassifier
from classifier.vit import ViTClassifier


def train_one(model_type, max_epochs=300, patience=15, num_workers=6):
    train_t = transforms.Compose([transforms.Resize((INPUT_SIZE, INPUT_SIZE)), transforms.ToTensor(),
                                  transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
                                  transforms.RandomRotation(90)])
    val_t = transforms.Compose([transforms.Resize((INPUT_SIZE, INPUT_SIZE)), transforms.ToTensor()])
    train_set, val_set, _, _ = build_nico_dataset("../../Datasets/NICO++", train_t, val_t, ind_context="dim")
    num_classes = train_set.num_classes
    batch_size = 32 if model_type == "resnet" else 16
    print(f"[NICO/{model_type}] classes={num_classes} train={len(train_set)} val={len(val_set)}", flush=True)
    model = ResNetClassifier(num_classes, 101, batch_size=batch_size, lr=1e-3) if model_type == "resnet" \
        else ViTClassifier(num_classes, batch_size=batch_size, lr=1e-3)
    logdir = f"classifier_logs/{model_type}/NICO"
    ckpt = ModelCheckpoint(dirpath=f"{logdir}/checkpoints", filename="best", save_top_k=1,
                           monitor="val_acc", mode="max", verbose=True)
    trainer = Trainer(max_epochs=max_epochs, accelerator="gpu", devices=1, precision=16,
                      logger=TensorBoardLogger(save_dir=logdir),
                      callbacks=[ckpt, EarlyStopping(monitor="val_acc", mode="max", patience=patience)])
    trainer.fit(model,
                train_dataloaders=DataLoader(train_set, batch_size=batch_size, shuffle=True,
                                             num_workers=num_workers, persistent_workers=True),
                val_dataloaders=DataLoader(val_set, batch_size=batch_size, shuffle=False,
                                           num_workers=num_workers, persistent_workers=True))
    print(f"[NICO/{model_type}] best -> {ckpt.best_model_path} (val_acc={ckpt.best_model_score})", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["resnet", "vit"])
    for m in ap.parse_args().models:
        train_one(m)
