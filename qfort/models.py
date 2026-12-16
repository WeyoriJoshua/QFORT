"""Classical, periodic and optional differentiable quantum models."""
import math
import torch
from torch import nn


class Detector(nn.Module):
    def __init__(self, dim, classes, kind="mlp", qubits=4, depth=2):
        super().__init__()
        self.kind = kind
        self.encoder = nn.Linear(dim, 16)
        self.project = nn.Linear(16, qubits)
        if kind == "mlp":
            self.branch = nn.Sequential(nn.Linear(qubits, qubits), nn.Tanh())
        elif kind == "periodic":
            self.theta = nn.Parameter(torch.zeros(qubits))
        elif kind == "quantum":
            import pennylane as qml
            self.theta = nn.Parameter(torch.zeros(depth, qubits, 2))
            dev = qml.device("default.qubit", wires=qubits)
            @qml.qnode(dev, interface="torch", diff_method="backprop")
            def circuit(inputs, weights):
                for d in range(depth):
                    for j in range(qubits):
                        qml.RY(inputs[..., j], wires=j)
                        qml.RY(weights[d,j,0], wires=j)
                        qml.RZ(weights[d,j,1], wires=j)
                    for j in range(qubits-1):
                        qml.CNOT(wires=[j,j+1])
                return [qml.expval(qml.PauliZ(j)) for j in range(qubits)]
            self.circuit = circuit
        else:
            raise ValueError(kind)
        self.head = nn.Linear(16 + qubits, classes)

    def forward(self, x):
        h = torch.tanh(self.encoder(x))
        z = math.pi * torch.tanh(self.project(h))
        if self.kind == "mlp":
            out = self.branch(z)
        elif self.kind == "periodic":
            out = torch.cos(z + self.theta)
        else:
            out = torch.stack(self.circuit(z, self.theta), dim=-1).to(h.dtype)
        return self.head(torch.cat([h, out], dim=-1))
