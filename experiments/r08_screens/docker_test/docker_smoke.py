"""Run the built submission image on the docker-test bundle and compare with the venv reference.

Inside the container: /submission = the image's code + assets, /bundle = make_docker_test.py output (read-only),
/out = results. Run with --network none: the submission must not download anything.
"""
import json
import time

import numpy as np

from submission import Submission

B = "/bundle/test/"
X = np.load(B + "images.npy", mmap_mode="r")
XN = np.load(B + "neg_images.npy", mmap_mode="r")
# test metadata as mappings (the official loader's other accepted form), negcons as tuples: both parsers run
meta = [dict(zip(("Metadata_Source", "Metadata_Batch", "Metadata_Plate"), m)) for m in json.load(open(B + "meta.json"))]
nmeta = [tuple(m) for m in json.load(open(B + "neg_meta.json"))]
y = np.load(B + "labels.npy")
g = np.load(B + "groups.npy")
ref = np.load("/bundle/ref_lp.npy")
t0 = time.time()
sub = Submission()
sub.adapt(X, meta, XN, nmeta)
p = sub.predict(X, meta, XN, nmeta)   # probabilities (default output)
dt = time.time() - t0
ok_shape = p.shape == (len(X), 2000) and p.dtype == np.float32
finite = bool(np.isfinite(p).all())
prob_ok = bool((p >= 0).all() and (p <= 1).all() and np.allclose(p.sum(1), 1, atol=1e-4))
lp = np.log(np.maximum(p.astype(np.float64), 1e-38))
live = (ref > -60) | (lp > -60)
r = dict(
    seconds=dt, n=len(X), shape_ok=ok_shape, finite=finite, prob_ok=prob_ok, meta_form="dict (test) + tuple (negcon)",
    argmax_agree=float((lp.argmax(1) == ref.argmax(1)).mean()),
    max_abs_diff_live=float(np.abs(lp - ref)[live].max()),
    mean_abs_diff_live=float(np.abs(lp - ref)[live].mean()),
    acc=float((lp.argmax(1) == y).mean()), acc_ref=float((ref.argmax(1) == y).mean()),
)
import torch, timm, numpy, scipy, skimage, sys
r["versions"] = dict(python=sys.version.split()[0], torch=torch.__version__, timm=timm.__version__,
                     numpy=numpy.__version__, scipy=scipy.__version__, skimage=skimage.__version__)
print(json.dumps(r, indent=1), flush=True)
json.dump(r, open("/out/docker_smoke.json", "w"), indent=1)
assert ok_shape and finite and prob_ok and r["argmax_agree"] >= 0.98, "container output differs from the reference"
print("CONTAINER SMOKE OK", flush=True)
