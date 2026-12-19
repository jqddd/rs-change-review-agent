"""Window matchers for an offline comparison. Outputs are measurements, not approvals."""
from __future__ import annotations
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from .landmarks import _phase
from .structural import _structure, _match_pair, gray

WEIGHTS = {
    "xfeat": ("xfeat.pt","0f5187fd7bedd26c7fe6acc9685444493a165a35ecc087b33c2db3627f3ea10b"),
    "loftr": ("loftr_outdoor.ckpt","21f5bec5968178e8bc8b7633441836fe5de4f47d861dd2cd7dc38e271b0479ec"),
}
POINT_METHODS = ("ncc", "sift", "xfeat", "xfeat_star", "loftr")
METHODS = ("phase", "ecc", *POINT_METHODS)


def points(source, dest):
    p = np.asarray(source, np.float32).reshape(-1, 2)
    q = np.asarray(dest, np.float32).reshape(-1, 2)
    if p.shape != q.shape or not np.isfinite(p).all() or not np.isfinite(q).all():
        raise ValueError("Invalid points")
    inside = ((p>=0)&(p<256)&(q>=0)&(q<256)).all(axis=1)
    return np.column_stack((p[inside], q[inside])).astype("<f4")


def match_sift(first, second, detector):
    kp1, a = detector.detectAndCompute(first.astype(np.uint8), None)
    kp2, b = detector.detectAndCompute(second.astype(np.uint8), None)
    if a is None or b is None or min(len(a), len(b)) < 2:
        return points([], [])
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    def mutual(src, dst):
        return {pair[0].queryIdx:pair[0].trainIdx for pair in matcher.knnMatch(src, dst, k=2)
                if len(pair)==2 and pair[0].distance<.75*pair[1].distance}
    forward, reverse = mutual(a,b), mutual(b,a)
    valid = [(i,j) for i,j in forward.items() if reverse.get(j)==i]
    return points([kp1[i].pt for i,j in valid], [kp2[j].pt for i,j in valid])


def match_ncc(first, second):
    a,b = [_structure(im, gradients=True) for im in (first, second)]
    src,dst = [], []
    for y in (49,102,154,207):
        for x in (49,102,154,207):
            m = _match_pair(a,b,x,y)
            if m and m["psr"]>=3.3 and m["roundtrip"]<=.55 and m["prominence"]>=.025:
                src.append([x,y])
                dst.append([x+m["dx"],y+m["dy"]])
    return points(src,dst)


def global_phase(first, second):
    images = [im-cv2.GaussianBlur(im,(0,0),3) for im in (first,second)]
    return _phase(*images)


def refine_ecc(first, second):
    # Initialisation and refinement are both charged to this standalone arm.
    phase = global_phase(first, second)
    if phase["response"] <= 0 or np.hypot(phase["dx"],phase["dy"])>12:
        return dict(valid=False, reason="no_phase_seed", phase=phase)
    matrix = np.array([[1,0,phase["dx"]],[0,1,phase["dy"]]],dtype="float32")
    try:
        score, fit = cv2.findTransformECC(first, second, matrix, cv2.MOTION_TRANSLATION,
                        (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,40,1.e-5), None,5)
    except cv2.error as exc:
        if exc.code != cv2.Error.StsNoConv:
            raise
        return dict(valid=False, reason="not_converged",phase=phase)
    if not np.isfinite([score,*fit[:,2]]).all():
        return dict(valid=False, reason="nonfinite",phase=phase)
    return dict(valid=True,dx=float(fit[0,2]),dy=float(fit[1,2]),response=float(score),phase=phase)


class Extractor:
    """One pinned, preloaded method. Torch and Kornia are optional for classical methods."""
    def __init__(self, method, root=None, device="cpu"):
        if method not in METHODS:
            raise ValueError(method)
        self.method=method
        self.info={"method":method,"device":"cpu","cv2":cv2.__version__,"numpy":np.__version__}
        if method=="sift":
            self.detector=cv2.SIFT_create(nfeatures=600,contrastThreshold=.015)
        if method in ("loftr","xfeat","xfeat_star"):
            import torch
            import kornia
            if device not in ("cuda","cpu"):
                raise ValueError("Unsupported device")
            torch.set_num_threads(1)
            key = "loftr" if method=="loftr" else "xfeat"
            filename, expected = WEIGHTS[key]
            path=Path(root)/filename
            if sha256(path.read_bytes()).hexdigest()!=expected:
                raise ValueError("Unrecognised matching weights")
            state=torch.load(path,map_location="cpu",weights_only=True)
            if key=="loftr":
                model=kornia.feature.LoFTR(pretrained=None)
                model.load_state_dict(state["state_dict"])
            else:
                model=kornia.feature.XFeat()
                model.net.load_state_dict(state.get("state_dict",state))
            self.device=device
            self.model=model.eval().to(device)
            self.info.update(torch=str(torch.__version__),kornia=kornia.__version__,device=device,
                             weight=filename,weight_sha256=expected)
            if device=="cuda":
                self.info["gpu"]=torch.cuda.get_device_name(0)

    def __call__(self,a,b):
        if any(x.shape!=(256,256,3) or x.dtype!=np.uint8 for x in (a,b)):
            raise ValueError("Only native RGB256 pairs")
        first,second=gray(a),gray(b)
        if self.method=="ncc":
            return match_ncc(first,second)
        if self.method=="sift":
            return match_sift(first,second,self.detector)
        if self.method=="phase":
            return global_phase(first,second)
        if self.method=="ecc":
            return refine_ecc(first,second)
        import torch
        with torch.inference_mode():
            x,y=[torch.from_numpy(im)[None,None].to(self.device)/255. for im in (first,second)]
            if self.method=="xfeat":
                p,q=self.model.match_xfeat(x,y,top_k=1024,min_cossim=.7)
            elif self.method=="xfeat_star":
                p,q=self.model.match_xfeat_star(x,y,top_k=1024)
            else:
                result=self.model(dict(image0=x,image1=y))
                mask=result["confidence"]>.35
                p,q=result["keypoints0"][mask],result["keypoints1"][mask]
            return points(p.cpu().numpy(),q.cpu().numpy())
