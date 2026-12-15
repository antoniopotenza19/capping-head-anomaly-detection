"""Exact leave-one-out medians using one stable sort per endpoint."""
import numpy as np
import pandas as pd

def peer_values(frame,feature,providers,min_peers):
    allowed=~frame.ambiguous&~frame.boundary&~frame.warmup&frame.supported&frame.peer_allowed&frame['head'].isin(providers)
    wide=frame.loc[allowed].pivot(index='endpoint',columns='head',values=feature)
    peer=np.full(len(frame),np.nan);count=np.zeros(len(frame),dtype=int);common=np.full(len(frame),np.nan)
    if wide.empty:return peer,common,count
    values=wide.to_numpy(float);finite=np.isfinite(values);n=finite.sum(axis=1);ordered_input=np.where(finite,values,np.inf)
    order=np.argsort(ordered_input,axis=1,kind='stable');ordered=np.take_along_axis(ordered_input,order,axis=1)
    rank=np.empty_like(order);rank[np.arange(len(order))[:,None],order]=np.arange(order.shape[1])[None,:]
    rows=np.arange(len(values));middle=(ordered[rows,np.maximum((n-1)//2,0)]+ordered[rows,np.maximum(n//2,0)])/2
    middle[n==0]=np.nan
    mapping=wide.index.get_indexer(frame.endpoint);found=mapping>=0;common[found]=middle[mapping[found]]
    positions={h:i for i,h in enumerate(wide.columns)}
    for h,idx in frame.groupby('head',sort=False).indices.items():
        col=positions.get(h)
        own=finite[:,col] if col is not None else np.zeros(len(values),bool)
        r=rank[:,col] if col is not None else np.full(len(values),order.shape[1])
        others=n-own.astype(int);left=np.maximum((others-1)//2,0);right=np.maximum(others//2,0)
        left=left+(own&(r<=left));right=right+(own&(r<=right))
        left=np.minimum(left,ordered.shape[1]-1);right=np.minimum(right,ordered.shape[1]-1)
        result=(ordered[rows,left]+ordered[rows,right])/2
        result[others<min_peers]=np.nan
        target_groups=mapping[idx];ok=target_groups>=0
        peer[idx[ok]]=result[target_groups[ok]];count[idx[ok]]=others[target_groups[ok]]
    return peer,common,count
