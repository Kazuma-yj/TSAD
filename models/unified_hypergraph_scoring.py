"""Dataset-agnostic frozen reconstruction and hypergraph evidence scoring."""
import numpy as np
from scipy.ndimage import uniform_filter1d


def residual_statistic(residual,state):
    r=np.asarray(residual,dtype=float)
    gamma=state['gamma']
    z=(r-gamma*state['center'])/(state['scale']**gamma)
    if state.get('precision') is not None:
        z=z@state['precision']
    energy=z*z
    count=max(1,int(np.ceil(energy.shape[1]*state['top_fraction'])))
    value=np.sort(energy,axis=1)[:,-count:].mean(1)
    width=state['width']
    return .5*value+.5*uniform_filter1d(value,size=width,mode='nearest')


def persistence(score,config):
    """Fixed generalized-mean pooling; its parameters never depend on scores."""
    x=np.logaddexp(0.,np.asarray(score,dtype=float))
    width,power,keep=config['width'],config['power'],config['keep']
    time_power=config.get('time_power',power)
    if width==1:return x
    if width<1 or width%2!=1 or power<1 or not 0<=keep<=1:raise ValueError('Invalid pooling recipe')
    powered=x**power
    if time_power==power:
        avg=np.maximum(uniform_filter1d(powered,size=width,mode='nearest'),0.)
    else:
        local=np.maximum(uniform_filter1d(x**time_power,size=width,mode='nearest'),0.)**(1/time_power)
        avg=local**power
    return np.maximum(keep*powered+(1-keep)*avg,0.)**(1/power)


def normal_tail(reference,score):
    return (1+len(reference)-np.searchsorted(reference,score,side='left'))/(len(reference)+1)


def calibrated_evidence(values,state):
    if state['mode']=='quantile':
        knots,target=state['knots'],state['values']
        if len(knots)<2:return np.zeros_like(values,dtype=float)
        out=np.interp(values,knots,target)
        out=np.where(values<knots[0],target[0]+(values-knots[0])*(target[1]-target[0])/(knots[1]-knots[0]),out)
        out=np.where(values>knots[-1],target[-1]+(values-knots[-1])*(target[-1]-target[-2])/(knots[-1]-knots[-2]),out)
        return np.arcsinh(out) if state.get('compress')=='asinh' else out
    if state['mode']=='tail':return -np.log(normal_tail(state['reference'],values))
    z=(values-state['center'])/state['scale']
    if state['mode']=='asinh':return np.arcsinh(z)
    if state['mode']=='tanh':return np.tanh(z)
    if state['mode']=='tanh3':return np.tanh(z/3)
    if state['mode']=='softsign':return z/(1+np.abs(z))
    raise ValueError(state['mode'])


def relation_score(errors,state):
    recipe=state['recipe'];values=np.log1p(errors)
    if 'channel' in state:
        cs=state['channel']
        if cs['mode']=='tail':
            values=np.column_stack([-np.log(normal_tail(cs['reference'][:,j],values[:,j]))
                                    for j in range(values.shape[1])])
        else:values=(values-cs['center'])/cs['scale']
        if 'node_weights' in state:
            weights=np.asarray(state['node_weights'])
            if weights.shape!=(values.shape[1],) or not np.isfinite(weights).all() or np.any(weights<0):
                raise ValueError('Node readout weights must be finite, nonnegative and match targets')
            values=values*weights
        if 'eligible_channels' in recipe:values=values[:,recipe['eligible_channels']]
    else:values=(values-state['error_center'])/state['error_scale']
    # A normal audit may accept no pairwise target on an entity. Its separate
    # readout then contributes zero, rather than the mean of an empty array.
    if values.shape[1] == 0:
        return np.zeros(len(values), dtype=float)
    return np.sort(values,axis=1)[:,-min(recipe['topk'],values.shape[1]):].mean(1)
