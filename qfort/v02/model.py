"""Batched differentiable exact circuit, with independent PennyLane parity tests."""
import math
import torch
from torch import nn


def rotate(state, angle, wire, n, kind):
    # Tensor axes: batch, wire 0, ..., wire n-1 (wire 0 is MSB).
    s = state.reshape(-1,*([2]*n)).movedim(wire+1,-1)
    a = angle.reshape(-1,*([1]*(n-1))) / 2
    u,v = s[...,0],s[...,1]
    if kind=="ry":
        c,t = torch.cos(a),torch.sin(a)
        out = torch.stack((c*u-t*v,t*u+c*v),dim=-1)
    elif kind=="rz":
        out = torch.stack((torch.exp(-1j*a)*u,torch.exp(1j*a)*v),dim=-1)
    else:
        raise ValueError(kind)
    return out.movedim(-1,wire+1).reshape(-1,2**n)


def circuit(z,theta,entangle=True):
    n=z.shape[1]
    device=z.device
    dtype=torch.complex128 if z.dtype==torch.float64 else torch.complex64
    s=torch.zeros((len(z),2**n),dtype=dtype,device=device)
    s[:,0]=1
    basis=torch.arange(2**n,device=device)
    for layer in theta:
        for j in range(n):
            s=rotate(s,z[:,j],j,n,"ry")
            s=rotate(s,layer[j,0],j,n,"rz")
            s=rotate(s,layer[j,1],j,n,"ry")
        if entangle:
            for j in range(n-1):
                source=1<<(n-1-j)
                target=1<<(n-2-j)
                permutation=basis ^ (((basis & source)!=0).long()*target)
                s=s[:,permutation]
    p=s.abs().square()
    signs=torch.stack([1-2*((basis>>(n-1-j))&1) for j in range(n)],dim=1).to(p.dtype)
    return p@signs


class Model(nn.Module):
    def __init__(self,dim,classes,kind="mlp",qubits=4,depth=2,entangle=True):
        super().__init__()
        self.kind,self.entangle=kind,entangle
        self.encoder=nn.Sequential(nn.Linear(dim,32),nn.LayerNorm(32),nn.GELU(),nn.Linear(32,24),nn.Tanh())
        self.project=nn.Linear(24,qubits)
        self.head=nn.Linear(24+qubits,classes)
        if kind=="mlp":
            self.branch=nn.Linear(qubits,qubits)
        elif kind in {"periodic","quantum","quantum_noent"}:
            self.theta=nn.Parameter(torch.empty(depth,qubits,2).uniform_(-.35,.35))
        else:
            raise ValueError(kind)

    def forward(self,x):
        h=self.encoder(x)
        z=math.pi*torch.tanh(self.project(h))
        if self.kind=="mlp":
            v=torch.tanh(self.branch(z))
        elif self.kind=="periodic":
            v=z
            for layer in self.theta:
                v=torch.cos(v+layer[:,0])+torch.sin(z+layer[:,1])
            v=v/2
        else:
            v=circuit(z,self.theta,self.entangle and self.kind!="quantum_noent")
        return self.head(torch.cat((h,v),dim=1))


def parity_report():
    """Independent simulator parity for values and first-order derivatives."""
    import pennylane as qml
    g=torch.Generator().manual_seed(271)
    reports=[]
    for q,d in [(2,1),(4,2),(6,2),(8,1)]:
        z=torch.randn(3,q,generator=g,dtype=torch.float64,requires_grad=True)
        t=torch.randn(d,q,2,generator=g,dtype=torch.float64,requires_grad=True)
        dev=qml.device("default.qubit",wires=q)
        @qml.qnode(dev,interface="torch",diff_method="backprop")
        def independent(x,w):
            for layer in w:
                for j in range(q):
                    qml.RY(x[...,j],wires=j)
                    qml.RZ(layer[j,0],wires=j)
                    qml.RY(layer[j,1],wires=j)
                for j in range(q-1):
                    qml.CNOT(wires=[j,j+1])
            return [qml.expval(qml.PauliZ(j)) for j in range(q)]
        a=circuit(z,t)
        b=torch.stack(independent(z,t),dim=-1)
        ga=torch.autograd.grad(a.square().sum(),(z,t))
        gb=torch.autograd.grad(b.square().sum(),(z,t))
        values=float((a-b).abs().max().detach())
        grads=max(float((u-v).abs().max().detach()) for u,v in zip(ga,gb))
        shifted=t.detach().clone()
        shifted[0,0,0]+=2*math.pi
        periodic=float((a-circuit(z,shifted)).abs().max().detach())
        if max(values,grads,periodic)>1e-8:
            raise AssertionError("Quantum numerical parity failed")
        reports.append(dict(qubits=q,depth=d,value_error=values,gradient_error=grads,periodic_error=periodic,
                            nonzero_theta_gradients=int((ga[1].abs()>1e-10).sum()),theta_parameters=t.numel()))
    return reports
