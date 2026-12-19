"""Diagnostic: distribution of the plate POSCON share s (target-LDA argmax, features / blend) by true plate type."""
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stress as S
from scipy.special import log_softmax
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

fold = sys.argv[1] if len(sys.argv) > 1 else "source_2"
df, neg = S.load_meta(500)
y, g = df.label.values, df.group.values
size = df.groupby("plate_key").image_id.transform("size").values
tplate = size >= 250
F = S.slog(np.load(S.D / "r06" / "train_feats.npy").astype(np.float32))
src = df.source_id.values
rows_all = np.arange(len(df))
tr, te = rows_all[src != fold], rows_all[src == fold]
Wtr = S.whiten_groups(S.build(F, tr, df.plate_key.values[tr], df, "plate", None, {}, {}), src[tr], 0.2)
Wte = S.whiten_groups(S.build(F, te, df.plate_key.values[te], df, "plate", None, {}, {}), src[te], 0.2)
pos = np.sort(df.loc[g == "poscon", "label"].unique())
mT = tplate[tr] & np.isin(g[tr], ["target", "poscon"])
lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto").fit(Wtr[mT], y[tr][mT])
PT = lda.predict_log_proba(Wte)
cnn = log_softmax(np.load(S.D / "r05" / f"{fold}_logits.npy").astype(np.float32), 1)
C = cnn[:, lda.classes_]; C -= np.logaddexp.reduce(C, 1, keepdims=True)
isp = np.isin(lda.classes_, pos)
keys = df.plate_key.values[te]
for name, P in [("feat", PT), ("cnn", C), ("blend", PT + 2 * C)]:
    st, sc = [], []
    for gi in S._groups(keys):
        s = isp[P[gi].argmax(1)].mean()
        (st if tplate[te][gi[0]] else sc).append(s)
    st, sc = np.array(st), np.array(sc)
    print(name, "target plates s: max %.3f p95 %.3f | compound plates s: min %.3f p5 %.3f p50 %.3f  n=%d/%d" % (
        st.max(), np.percentile(st, 95), sc.min(), np.percentile(sc, 5), np.median(sc), len(st), len(sc)))
    for thr in [0.1, 0.2, 0.3, 0.5]:
        print(f"   thr {thr}: target misrouted {np.mean(st >= thr):.3f}  compound misrouted {np.mean(sc < thr):.3f}")
