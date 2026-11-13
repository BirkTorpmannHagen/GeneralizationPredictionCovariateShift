"""Download ILSVRC2012 validation from the gated HF repo ILSVRC/imagenet-1k (validation shards only) and
write it as an ImageFolder: ~/Datasets/imagenet/val/<wnid>/<n>.JPEG. Shards are deleted after conversion."""
import importlib.util, os, shutil
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

REPO = "ILSVRC/imagenet-1k"
OUT = os.path.expanduser("~/Datasets/imagenet/val")
TMP = os.path.expanduser("~/Datasets/_hf_imagenet_tmp")
os.makedirs(OUT, exist_ok=True)

cp = hf_hub_download(REPO, "classes.py", repo_type="dataset")
spec = importlib.util.spec_from_file_location("classes", cp); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
wnids = list(mod.IMAGENET2012_CLASSES.keys())   # HF label i == i-th wnid (sorted order)
assert len(wnids) == 1000
for w in wnids: os.makedirs(os.path.join(OUT, w), exist_ok=True)

n_total = 0
for i in range(14):
    name = f"data/validation-{i:05d}-of-00014.parquet"
    p = hf_hub_download(REPO, name, repo_type="dataset", local_dir=TMP)
    pf = pq.ParquetFile(p)
    for batch in pf.iter_batches(batch_size=256, columns=["image", "label"]):
        for img, lab in zip(batch.column("image").to_pylist(), batch.column("label").to_pylist()):
            n_total += 1
            with open(os.path.join(OUT, wnids[lab], f"val_{n_total:05d}.JPEG"), "wb") as f:
                f.write(img["bytes"])
    del pf; os.remove(p)
    print(f"[shard {i + 1}/14] images so far: {n_total}", flush=True)
shutil.rmtree(TMP, ignore_errors=True)
print("done", n_total, flush=True)
