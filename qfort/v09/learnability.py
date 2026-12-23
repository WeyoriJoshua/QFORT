import numpy as np
import torch
import torch.nn.functional as F
from qfort.v07.runner import model_instance
from qfort.v02.runner import predict
from sklearn.ensemble import HistGradientBoostingClassifier

METHODS=("ce","weighted_ce","focal","balanced_softmax","logit_adjustment","balanced_sampling","hgb")

def objective(logits,y,counts,method):
    prior=counts/counts.sum()
    if method=="weighted_ce":
        return F.cross_entropy(logits,y,weight=1/prior)
    if method=="balanced_softmax":
        return F.cross_entropy(logits+prior.log(),y)
    if method=="focal":
        ce=F.cross_entropy(logits,y,reduction="none")
        return ((1-ce.neg().exp()).square()*ce).mean()
    return F.cross_entropy(logits,y)

def fit(x,y,k,method,seed,lr,epochs):
    counts=torch.bincount(y,minlength=k).float()
    if (counts==0).any(): raise ValueError("Missing training class")
    if method=="hgb":
        m=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=int(lr),learning_rate=.1,random_state=seed).fit(x.numpy(),y.numpy())
        return lambda z: np.log(np.maximum(m.predict_proba(z.numpy()),1e-30))
    torch.manual_seed(seed)
    m=model_instance(x,k,"mlp",seed)
    opt=torch.optim.SGD(m.parameters(),lr=lr)
    g=torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        ids=torch.multinomial(1/counts[y],len(y),replacement=True,generator=g) if method=="balanced_sampling" else torch.randperm(len(y),generator=g)
        m.train()
        for batch in ids.split(128):
            opt.zero_grad()
            loss=objective(m(x[batch]),y[batch],counts,method)
            loss.backward();opt.step()
    def infer(z):
        logits=predict(m,z)
        if method=="logit_adjustment": logits=logits-(counts/counts.sum()).log()
        return logits.numpy()
    return infer
