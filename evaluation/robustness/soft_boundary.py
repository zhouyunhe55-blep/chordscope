"""Soft learned boundary scores change transition COST, never snap to a beat grid."""
import numpy as np


def decode(observation,names,boundary_scores,base_penalty=30.,strength=.5):
    if not 0<=strength<=1 or len(observation)!=len(boundary_scores):raise ValueError('Invalid boundary prior')
    scores=np.asarray(boundary_scores)
    if not np.isfinite(scores).all() or ((scores<0)|(scores>1)).any():raise ValueError('Expected finite scores in [0,1]')
    frames,states=observation.shape
    penalties=np.asarray(base_penalty*(1-strength*scores),dtype=observation.dtype)
    current=observation[0].copy();current[1:]=-np.inf
    back=np.zeros((frames,states),np.int32);indices=np.arange(states)
    for t in range(1,frames):
        best=int(current.argmax());change=current[best]-penalties[t]
        stay=current>change
        back[t]=np.where(stay,indices,best)
        current=np.maximum(current,change)+observation[t]
    state=int(current.argmax());path=[state]
    for t in range(frames-1,0,-1):state=int(back[t,state]);path.append(state)
    return [names[i] for i in path[::-1]]
