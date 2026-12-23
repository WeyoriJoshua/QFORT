import numpy as np
from scipy.optimize import linprog

def allocation(counts,target):
    """Oracle: maximize target exposure up to equal global class budget,
    then minimize absolute deviation from uniform exposure across classes."""
    counts=np.asarray(counts);n,k=counts.shape; sizes=counts.sum(1)
    if (sizes<=0).any() or not 0<=target<k: raise ValueError("Invalid support")
    goal=sizes.sum()/k
    cap=min(goal,sizes[counts[:,target]>0].sum())
    # Variables are exposure masses, plus positive/negative deviations.
    A=np.zeros((n+k+1,n*k+2*k));b=np.r_[sizes,np.full(k,goal),cap]
    for i in range(n): A[i,i*k:(i+1)*k]=1
    for c in range(k):
        A[n+c,c:n*k:k]=1;A[n+c,n*k+c]=-1;A[n+c,n*k+k+c]=1
    A[-1,target:n*k:k]=1
    bounds=[(0,None) if v else (0,0) for v in counts.ravel()]+[(0,None)]*(2*k)
    res=linprog(np.r_[np.zeros(n*k),np.ones(2*k)],A_eq=A,b_eq=b,bounds=bounds,method="highs")
    if not res.success: raise ValueError(res.message)
    q=res.x[:n*k].reshape(n,k)/sizes[:,None]
    return q

def grid(seeds,mode):
    for seed in seeds:
        for share in (.1,1.):
            for objective in ("ce","weighted_ce","balanced_sampling","oracle_sampling"):
                yield [seed,share,objective,"fedavg",0,"clean",0.,"mlp"]
            for objective in ("weighted_ce","oracle_sampling"):
                for method in ("fedavg","median","geomedian","krum","multikrum","fltrust_style","qfort_adaptive"):
                    for faults,attack in ((2,"reverse"),(4,"replacement"),(2,"reference_aligned")):
                        if method in ("krum","multikrum") and 10<2*faults+3: continue
                        for coverage in ((0.,1.) if method in ("fltrust_style","qfort_adaptive") else (0.,)):
                            yield [seed,share,objective,method,faults,attack,coverage,"mlp"]
            for kind in ("periodic","quantum","quantum_noent"):
                for faults,attack in ((0,"clean"),(2,"reverse")):
                    yield [seed,share,"ce","fedavg",faults,attack,0.,kind]
