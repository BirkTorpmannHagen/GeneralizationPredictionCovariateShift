"""Accuracy diagnostic per (dataset, architecture): train / ind_val / ind_test / natural-shift accuracy, chance level,
score-label pairing check and fold bookkeeping. Used to decide utils.EXCLUDED_BLOCKS (train - ind_val > 0.30).
Reads the raw feature CSVs directly, so excluded combinations are still listed. Output: figures/accuracy_diagnostic.csv."""
import os, glob, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
from experiments.accuracy_prediction import _is_synthetic_shift_type, _parse_shift_type_from_fold
DS = ["CCT","OfficeHome","Office31","NICO","Camelyon17","IWildCam","ImageNet","PACS","DomainNet"]
rows = []
for m in ["resnet","vit"]:
    for ds in DS:
        fs = sorted(glob.glob(f"data/{m}/feature_data/{ds}_*_softmax.csv")) or sorted(glob.glob(f"data/{m}/feature_data/{ds}_*_msp.csv"))
        if not fs:
            rows.append(dict(Dataset=ds, Model=m, status="NO FEATURE DATA")); continue
        df = pd.concat([pd.read_csv(f, usecols=lambda c: c in ("fold","feature","acc","class","idx")) for f in fs], ignore_index=True)
        df["acc"] = df["acc"].astype(float)
        g = df.groupby("fold").acc.agg(["mean","size"])
        st = {f: _parse_shift_type_from_fold(f) for f in g.index}
        nat = [f for f in g.index if f not in ("train","ind_val","ind_test") and st[f] != "ind" and not _is_synthetic_shift_type(st[f])]
        odd = [f for f in g.index if "_" in f and f not in ("ind_val","ind_test") and not _is_synthetic_shift_type(st[f])]
        syn = [f for f in g.index if _is_synthetic_shift_type(st[f])]
        K = int(df["class"].max()) + 1 if "class" in df else np.nan
        iv = df[df.fold == "ind_val"]
        d = f"data/softmax/{m}/{ds}"
        dump_acc = {}
        for f in ["ind_val","ind_test"] + nat:
            p = f"{d}/{f}.npz"
            if os.path.exists(p):
                z = np.load(p); dump_acc[f] = float((z["p"].argmax(1) == z["y"]).mean()); K = z["p"].shape[1]; hasz = "z" in z.files
        mild = [f for f in syn if f.endswith("_0.025")]
        rows.append(dict(Dataset=ds, Model=m, status="ok", classes=K, chance=round(1/K,3),
                         train=g["mean"].get("train", np.nan), ind_val=g["mean"].get("ind_val", np.nan), ind_test=g["mean"].get("ind_test", np.nan),
                         n_val=int(g["size"].get("ind_val", 0)), n_test=int(g["size"].get("ind_test", 0)),
                         mildest_synth=float(g.loc[mild, "mean"].mean()) if mild else np.nan, n_synth=len(syn),
                         natural="; ".join(f"{f}={g.loc[f,'mean']:.2f}(n={int(g.loc[f,'size'])})" for f in nat),
                         nat_mean=float(g.loc[nat, "mean"].mean()) if nat else np.nan,
                         corr_msp=float(np.corrcoef(iv.feature, iv.acc)[0,1]) if len(iv) > 5 and iv.acc.nunique() > 1 else np.nan,
                         dump_val=dump_acc.get("ind_val", np.nan), dump_test=dump_acc.get("ind_test", np.nan),
                         dump_folds=len(glob.glob(f"{d}/*.npz")), odd_fold_names=",".join(odd)))
R = pd.DataFrame(rows); pd.set_option("display.width", 260); pd.set_option("display.max_colwidth", 120)
print(R[["Dataset","Model","status","classes","chance","train","ind_val","ind_test","n_val","n_test","mildest_synth","nat_mean","corr_msp","dump_val","dump_test","n_synth","dump_folds"]].round(3).to_string(index=False))
print(); print(R[R.status=="ok"][["Dataset","Model","natural","odd_fold_names"]].to_string(index=False))
R["gen_gap"] = R["train"] - R["ind_val"]
R.to_csv("figures/accuracy_diagnostic.csv", index=False)
