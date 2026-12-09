"""One architecture: frozen reconstruction + neural hypergraph + additive score.

No dataset names are consulted by this inference implementation. Fitted normal
statistics and numeric hyperparameters live in the model package.
"""
from contextlib import nullcontext
from pathlib import Path
import json
import joblib
import numpy as np
import torch
from .unified_hypergraph_scoring import (
    calibrated_evidence,
    normal_tail,
    persistence,
    relation_score,
    residual_statistic,
)


@torch.no_grad()
def collect_backbone_residuals(model, x, config, *, phases=1, device="cpu"):
    """Return reconstruction residuals aligned to raw indices 128 through T-1.

    Each window scores its core. The final window repeats the last observed
    value to fill its context window, and only observed positions are returned.
    """
    window = config["window"]
    context = config["deta_context"]
    core = window - context
    if not 0 < context < window:
        raise ValueError("Context must lie strictly between zero and window size")
    offsets = [core * i // phases for i in range(phases)] if phases in (1, 4) else []
    if not offsets or max(offsets) + context > 128:
        raise ValueError("Backbone phases/context must fit within the 128-point warmup")
    if len(x) <= 128:
        raise ValueError("Backbone inference requires more than 128 points")

    values = torch.as_tensor(x, dtype=torch.float32)
    device = torch.device(device)
    model.eval()
    amp_dtype = config["amp_dtype"]
    if amp_dtype not in ("none", "bf16"):
        raise ValueError(f"Unsupported amp_dtype: {amp_dtype}")
    autocast = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if amp_dtype == "bf16" and device.type == "cuda"
        else nullcontext()
    )
    batch_size = int(config["batch_size"])
    positions = torch.arange(window)
    residuals = []
    for offset in offsets:
        starts = torch.arange(offset, len(values) - context, core)
        parts = []
        for batch_starts in starts.split(batch_size):
            raw_index = batch_starts[:, None] + positions
            score_mask = ((raw_index >= 128) & (raw_index < len(values))
                          & (positions >= context))
            windows = values[raw_index.clamp_max(len(values) - 1)].to(device)
            with autocast:
                reconstruction = model(windows)
            error = reconstruction.float() - windows.float()
            parts.append(error[score_mask.to(device)].cpu().numpy())
        aligned = np.concatenate(parts)
        if not np.isfinite(aligned).all():
            raise FloatingPointError("Non-finite reconstruction residuals")
        residuals.append(aligned)
    return np.stack(residuals).mean(0)


class UnifiedHypergraphDetector:
    def __init__(self,directory,device='cpu'):
        self.directory=Path(directory);self.device=torch.device(device)
        self.metadata=json.loads((self.directory/'detector.json').read_text(encoding='utf-8'))
        self.fusion=joblib.load(self.directory/'fusion.joblib')
        self.relation=joblib.load(self.directory/'relation.joblib');self._backbone=None

    @torch.no_grad()
    def reconstruction_residuals(self,x):
        from models.mstfad import MSTFAD
        cfg=self.metadata['backbone_config']
        if self._backbone is None:
            ck=torch.load(self.directory/'backbone.pt',map_location='cpu',weights_only=True)
            model=MSTFAD(**self.metadata['backbone_kwargs'])
            model.load_state_dict({k:v for k,v in ck['model_state'].items() if not k.startswith(('deta_predictor.','deta_calibrator.'))},strict=True)
            self._backbone=model.to(self.device).eval().requires_grad_(False)
        return collect_backbone_residuals(self._backbone, x, cfg,
            phases=self.fusion['rec']['statistic']['phases'], device=self.device)

    def score(self,data,*,residuals=None,alpha=.02):
        x=np.asarray(data,dtype=np.float32)
        if x.ndim!=2 or x.shape[1]!=self.metadata['input_dims'] or len(x)<=128 or not np.isfinite(x).all():
            raise ValueError('Expected finite preprocessed sequence with trained feature order, T>128')
        if not 0<alpha<1:raise ValueError('alpha must be in (0,1)')
        residual=self.reconstruction_residuals(x) if residuals is None else np.asarray(residuals)
        if residual.shape!=(len(x)-128,x.shape[1]) or not np.isfinite(residual).all():
            raise ValueError('Residuals must align with original indices 128..T-1')
        rs=self.fusion['rec'];hs=self.fusion['hypergraph'];recipe=self.fusion['recipe']
        rec=residual_statistic(residual,rs['statistic'])
        extra={}
        if 'lower_order' in hs:
            order_errors=self.relation.errors_by_order(x,device=str(self.device))
            relation=relation_score(order_errors['mixed'][128:],hs)
            low=hs['lower_order']
            low_score=relation_score(order_errors['pairwise'][128:],low)
            low_evidence=calibrated_evidence(low_score,low['evidence'])
            h=calibrated_evidence(relation,hs['evidence'])+low['weight']*low_evidence
            extra=dict(pairwise_relation=low_score,pairwise_evidence=low_evidence)
        else:
            relation=relation_score(self.relation.errors(x,device=str(self.device))[128:],hs)
            h=calibrated_evidence(relation,hs['evidence'])
        a=calibrated_evidence(rec,rs['evidence'])
        fused=a+recipe['weight']*h
        score=persistence(fused,recipe['persistence'])
        p=normal_tail(self.fusion['reference'],score)
        return dict(raw_index=np.arange(128,len(x)),rec=rec,relation=relation,
                    rec_evidence=a,relation_evidence=h,fused=fused,score=score,probability=p,alarm=p<=alpha,**extra)
