"""Order-complete hyperedges using the existing learned parameters.

An edge with one source and one target is an ordinary directed pairwise edge.
The existing additive predictor is its exact sum; multi-source corrections
remain audited against that sum. Crucially, normal readout support is now the
union of lower-order predictive evidence and additional higher-order evidence.
No additional predictor, trainable parameter or backbone update is required.
"""
from __future__ import annotations
import copy
import numpy as np
import torch
from models.dynamic_lagged_hypergraph import DirectedLaggedNetwork, DynamicLaggedHypergraph


class OrderCompleteNetwork(DirectedLaggedNetwork):
    def pairwise_messages(self, x):
        """[batch,target,source] messages; each depends on exactly one source."""
        x = x.flatten(2)
        h = torch.tanh(torch.einsum('bca,cah->bch', x, self.null.w1) + self.null.b1)
        h = torch.tanh(torch.einsum('bch,chq->bcq', h, self.null.w2) + self.null.b2)
        messages = (torch.einsum('bch,jch->bjc', h, self.null.readout)
                    + torch.einsum('bca,jca->bjc', x, self.null.linear))
        return messages * self.null.mask

    def hyperedge_terms(self, x, audited=True):
        prediction, _, higher, w, lag = super().forward(x, audited=audited, details=True)
        return dict(pairwise=self.pairwise_messages(x), bias=self.null.bias,
                    higher=higher*self.accepted if audited else higher,
                    incidence=w, lag=lag, prediction=prediction)


class OrderCompleteHypergraph(DynamicLaggedHypergraph):
    """Same efficient predictor; explicit size-two edges and degree-aware audit."""
    def build_network(self):
        return OrderCompleteNetwork(len(self.center), len(self.lags), self.hidden, self.edges, self.null_hidden)

    @classmethod
    def from_trained(cls, previous):
        model = cls()
        model.__dict__.update(copy.deepcopy(previous.__getstate__()))
        model._model = None
        model.score_mode = 'all'
        return model

    def audit_pairwise(self, fit, selection, device='cuda'):
        """Use the original normal audit segment; never touch test/calibration.

Centered deletion keeps fitted intercepts intact. Source deletion gain is a
finite-model diagnostic and is not a causal or minimality claim.
"""
        torch.set_num_threads(3)
        model = self.network(device)
        reference_ids = np.linspace(128,len(fit)-1,min(4096,len(fit)-128),dtype=int)
        ids = np.arange(self.split_protocol['audit_start'],len(selection))
        ids = ids[np.linspace(0,len(ids)-1,min(16000,len(ids)),dtype=int)]
        with torch.no_grad():
            reference = torch.as_tensor(self.attributes(fit,reference_ids),device=device)
            center = torch.cat([model.pairwise_messages(b).cpu() for b in reference.split(256)]).mean(0).numpy()
            x = torch.as_tensor(self.attributes(selection,ids),device=device)
            messages=[];predictions=[]
            for b in x.split(256):
                messages.append(model.pairwise_messages(b).cpu().numpy())
                predictions.append(model.null(b).cpu().numpy())
        g=np.concatenate(messages)-center
        pred=np.concatenate(predictions)
        target=((selection[ids]-self.center)/self.scale).astype(np.float32)
        marginal=((fit-self.center)/self.scale).mean(0)
        e0=(target-marginal)**2;e1=(target-pred)**2
        blocks=np.array_split(np.arange(len(ids)),8)
        gain=np.stack([(e0[b]-e1[b]).mean(0) for b in blocks])
        r2=(e0.mean(0)-e1.mean(0))/np.maximum(e0.mean(0),1e-8)
        lower=gain.mean(0)-1.96*gain.std(0,ddof=1)/np.sqrt(8)
        deletion=(pred[:,:,None]-g-target[:,:,None])**2-e1[:,:,None]
        dg=np.stack([deletion[b].mean(0) for b in blocks])
        dlower=dg.mean(0)-1.96*dg.std(0,ddof=1)/np.sqrt(8)
        edge_ok=(dlower>0)&((dg>0).sum(0)>=6)
        np.fill_diagonal(edge_ok,False)
        target_ok=(r2>self.min_gain)&(lower>0)&((gain>0).sum(0)>=6)&edge_ok.any(1)
        edge_ok &= target_ok[:,None]
        self.pairwise_accepted=edge_ok
        self.pairwise_confidence=np.where(target_ok,np.clip(r2,0,1),0.)
        self.pairwise_audit=dict(normal_points=len(ids),normal_audit_start=int(ids[0]),
            accepted_targets=int(target_ok.sum()),accepted_edges=int(edge_ok.sum()),
            accepted=edge_ok.tolist(),target_supported=target_ok.tolist(),confidence=self.pairwise_confidence.tolist(),
            relative_predictive_gain=r2.tolist(),marginal_mse=e0.mean(0).tolist(),additive_mse=e1.mean(0).tolist(),
            block_target_gain=gain.tolist(),centered_deletion_gain=dg.mean(0).tolist(),
            caution='Descriptive temporal-block finite-model evidence; not independent confidence intervals or causality. Audit validates readout support; fitted pairwise messages are not pruned.')
        return self

    def readout_weights(self, rho, confidence=True):
        if not 0<=rho<=1:raise ValueError('rho must be in [0,1]')
        higher=self.state['accepted'].numpy().any(1).astype(float)
        lower=self.pairwise_confidence if confidence else self.pairwise_accepted.any(1).astype(float)
        return (1-rho)+rho*np.maximum(higher,lower)

    def pairwise_incidence(self):
        """Normal-supported size-two incidences (source,target), no self edges."""
        target,source=np.where(self.pairwise_accepted)
        return np.stack([source,target],axis=1)

    def errors_by_order(self, x, device='cpu', batch_size=256):
        """One forward pass supplies additive and interaction-aware residuals."""
        model=self.network(device);pair=[];mixed=[]
        with torch.no_grad():
            for start in range(0,len(x),8192):
                left=max(0,start-128)
                a=self.attributes(x[left:min(len(x),start+8192)])[start-left:]
                for b in torch.as_tensor(a,device=device).split(batch_size):
                    pred,base,_,_,_=model(b,details=True)
                    pair.append(base.cpu().numpy());mixed.append(pred.cpu().numpy())
        z=(np.asarray(x)-self.center)/self.scale
        return dict(pairwise=((np.concatenate(pair)-z)**2).astype(np.float32),
                    mixed=((np.concatenate(mixed)-z)**2).astype(np.float32))
