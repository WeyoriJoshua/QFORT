"""Exact-function equivalence controls, not a trained quantum benchmark."""
import numpy as np

def ry(theta):
    c,s=np.cos(theta/2),np.sin(theta/2)
    return np.array([[c,-s],[s,c]])

def quantum_control(theta=.37):
    state=np.array([1.,0.])
    a=ry(theta)@state
    b=ry(theta+2*np.pi)@state
    return {"probability_error":float(np.max(np.abs(a*a-b*b))),
            "euclidean_distance":float(2*np.pi),
            "circular_distance":float(abs(np.arctan2(np.sin(2*np.pi),np.cos(2*np.pi)))),
            "raw_trust":float(np.exp(-(2*np.pi)**2)),
            "equivalent_trust":1.}

def classical_control(seed=101):
    rng=np.random.default_rng(seed)
    x=rng.normal(size=(32,4));w=rng.normal(size=(4,6))
    b=rng.normal(size=6);v=rng.normal(size=(6,3))
    p=np.arange(6)[::-1]
    a=np.maximum(x@w+b,0)@v
    z=np.maximum(x@w[:,p]+b[p],0)@v[p]
    distance=np.linalg.norm(np.r_[(w-w[:,p]).ravel(),b-b[p],(v-v[p]).ravel()])
    return {"output_error":float(np.max(np.abs(a-z))),"parameter_distance":float(distance)}
