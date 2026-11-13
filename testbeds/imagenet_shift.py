from testbeds.base import *
from datasets.imagenet_shift_datasets import build_imagenet_shift_dataset
from classifier.resnetclassifier import ResNetClassifier
from classifier.vit import ViTClassifier

# Base ImageNet val (ILSVRC2012), 1000 wnid subdirs. Must exist on the target machine.
IMAGENET_VAL = os.environ.get("IMAGENET_VAL", "../../Datasets/imagenet/val")
IMAGENET_SHIFT_ROOT = "../../Datasets/imagenet_shift"
VARIANT = os.environ.get("IMAGENET_VARIANT", "imagenet-v2")   # imagenet-v2 | imagenet-r | imagenet-a


class ImageNetShiftTestBed(BaseTestBed):
    """ImageNet with a pretrained backbone (NO training). Organic OOD = a shift variant.

    Uses the torchvision-pretrained 1000-class head so accuracy is meaningful without
    fine-tuning. Reuses the repo feature interface (get_encoding / latent_dim) via
    ResNetClassifier, then restores the pretrained fc weights.

    TODO (verify on-machine):
      * ViT backbone: mirror this with ViTClassifier + its pretrained head.
      * imagenet-r / imagenet-a cover 200 classes: the head is sliced to those 200 classes and the
        in-distribution folds are restricted to them (see datasets/imagenet_shift_datasets.py), so
        accuracy is a 200-way accuracy. imagenet-v2 needs no masking.
    """

    def __init__(self, model="resnet", mode="normal", sampler="RandomSampler", batch_size=32, pretrained=True, variant=None):
        super().__init__(mode=mode, model=model, sampler=sampler, batch_size=batch_size)
        self.variant = variant or VARIANT
        assert model in ("resnet", "vit")
        self.trans = transforms.Compose([
            transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
            transforms.ToTensor(),
        ])
        (_, self.ind_val, self.ind_test, self.ood_val, self.ood_test, self.subset_idx) = \
            build_imagenet_shift_dataset(IMAGENET_SHIFT_ROOT, IMAGENET_VAL, self.trans, variant=self.variant)
        self.ind_train = self.ind_val               # no training; reference set = ind_val
        self.num_classes = 1000 if self.subset_idx is None else len(self.subset_idx)

        # pretrained backbone + restore the pretrained 1000-class head (sliced to the 200 covered classes for R/A,
        # which is equivalent to masking logits to the subset)
        import torchvision.models as tvm
        idx = None if self.subset_idx is None else torch.as_tensor(self.subset_idx)
        if model == "resnet":
            self.classifier = ResNetClassifier(self.num_classes, 101).to("cuda").eval()
            head = self.classifier.model.fc
            pre_head = tvm.resnet101(weights=tvm.ResNet101_Weights.IMAGENET1K_V2).fc
        else:
            self.classifier = ViTClassifier(self.num_classes).to("cuda").eval()
            head = self.classifier.model.heads.head
            pre_head = tvm.vit_b_16(weights=tvm.ViT_B_16_Weights.IMAGENET1K_V1).heads.head   # same weights ViTClassifier loads
        w, b_ = pre_head.weight.data, pre_head.bias.data
        head.weight.data.copy_(w if idx is None else w[idx])
        head.bias.data.copy_(b_ if idx is None else b_[idx])
        self.classifier = self.classifier.to("cuda").eval()
        self.glow = None
        self.mode = mode

    def get_ood_dict(self):
        return {f"{self.variant} Val": self.dl(self.ood_val),
                f"{self.variant} Test": self.dl(self.ood_test)}


class ImageNetV2TestBed(ImageNetShiftTestBed):
    def __init__(self, **kw):
        super().__init__(variant="imagenet-v2", **kw)


class ImageNetRTestBed(ImageNetShiftTestBed):
    def __init__(self, **kw):
        super().__init__(variant="imagenet-r", **kw)


class ImageNetATestBed(ImageNetShiftTestBed):
    def __init__(self, **kw):
        super().__init__(variant="imagenet-a", **kw)
