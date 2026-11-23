from testbeds.base import *
from datasets.imagenet_shift_datasets import build_imagenet_dataset

# Base ImageNet val (ILSVRC2012), 1000 wnid subdirs. Must exist on the target machine.
IMAGENET_VAL = os.environ.get("IMAGENET_VAL", "../../Datasets/imagenet/val")
IMAGENET_SHIFT_ROOT = "../../Datasets/imagenet_shift"


class ImageNetTestBed(BaseTestBed):
    """ImageNet with a pretrained backbone (NO training); full 1000-way head for every fold.

    In-distribution = ImageNet val; synthetic folds = shifts of ind_test (base testbed); organic folds =
    ImageNet-R and ImageNet-A. See datasets/imagenet_shift_datasets.py. ResNet-101 and ViT-B/16, both with their
    torchvision-pretrained head restored (the repo classifier classes are used for the feature interface).
    """

    def __init__(self, model="resnet", mode="normal", sampler="RandomSampler", batch_size=32, pretrained=True):
        super().__init__(mode=mode, model=model, sampler=sampler, batch_size=batch_size)
        assert model in ("resnet", "vit")
        self.trans = transforms.Compose([transforms.Resize((INPUT_SIZE, INPUT_SIZE)), transforms.ToTensor()])
        self.ind_train, self.ind_val, self.ind_test, self.organic = build_imagenet_dataset(IMAGENET_SHIFT_ROOT, IMAGENET_VAL, self.trans)
        # no training: ind_train is a held-out slice of val used only as the detectors' reference set (disjoint from ind_val)
        self.num_classes = 1000

        import torchvision.models as tvm
        if model == "resnet":
            self.classifier = ResNetClassifier(1000, 101).to("cuda").eval()
            # Load the COMPLETE torchvision V2 weights (backbone and head). ResNetClassifier builds its own backbone from the
            # legacy V1 weights, so restoring only the head leaves a mismatched backbone/head pair (chance accuracy), and V1
            # itself is far less accurate than V2 under this repo's ToTensor-only preprocessing (no mean/std normalisation).
            self.classifier.model.load_state_dict(tvm.resnet101(weights=tvm.ResNet101_Weights.IMAGENET1K_V2).state_dict())
        else:
            self.classifier = ViTClassifier(1000).to("cuda").eval()
            # ViTClassifier's backbone is torchvision's IMAGENET1K_V1; restore the matching head
            pre_head = tvm.vit_b_16(weights=tvm.ViT_B_16_Weights.IMAGENET1K_V1).heads.head
            self.classifier.model.heads.head.load_state_dict(pre_head.state_dict())
        self.classifier = self.classifier.to("cuda").eval()
        self.glow = None
        self.mode = mode

    def get_ood_dict(self):
        return {name: self.dl(ds) for name, ds in self.organic.items()}

    def ood_loaders(self):
        """Organic folds in "normal" mode; synthetic folds are shifts of the 5k subset ind_test.shift_base (the full
        25k ind_test would make every one of the 20 intensities x 9 families re-process 25k images)."""
        if self.mode == "normal":
            return super().ood_loaders()
        full, self.ind_test = self.ind_test, self.ind_test.shift_base
        try:
            return super().ood_loaders()
        finally:
            self.ind_test = full
