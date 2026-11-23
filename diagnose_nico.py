"""NICO sanity check after retraining: in-distribution accuracy and the predicted-class histogram per organic domain.
Writes figures/nico_diagnostic.txt; exits 1 if any in-distribution test accuracy is below MIN_ACC."""
import sys
import numpy as np
import torch
from collections import Counter
from testbeds.nico import NICOTestBed

MIN_ACC = 0.5
lines, ok = [], True
for model in ["resnet", "vit"]:
    bench = NICOTestBed(model=model, mode="normal", batch_size=32)
    net = bench.classifier.eval()
    sets = {"ind_test": bench.ind_test, **bench.oods}
    for name, ds in sets.items():
        loader = torch.utils.data.DataLoader(ds, batch_size=32, shuffle=False, num_workers=4)
        preds, ys = [], []
        with torch.no_grad():
            for x, y, _ in loader:
                preds.append(net(x.cuda()).argmax(1).cpu()); ys.append(y)
        p, y = torch.cat(preds).numpy(), torch.cat(ys).numpy()
        acc = float((p == y).mean())
        top = Counter(p.tolist()).most_common(5)
        share = sum(c for _, c in top) / len(p)
        lines.append(f"{model:7s} {name:10s} n={len(p):5d} acc={acc:.3f} distinct_pred_classes={len(set(p.tolist()))} top5_pred_share={share:.2f} top5={top}")
        print(lines[-1], flush=True)
        if name == "ind_test" and acc < MIN_ACC:
            ok = False
open("figures/nico_diagnostic.txt", "w").write("\n".join(lines) + "\n")
sys.exit(0 if ok else 1)
