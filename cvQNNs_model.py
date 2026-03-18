import pennylane as qml
from pennylane import numpy as np

np.random.seed(42)

def Ux(x):
    qml.RY(x,wires=1)

def Uimag(theta):
    qml.RX(np.pi/2,wires=1)
    if theta>0:
        qml.PauliX(wires=1)
    qml.ctrl(qml.RX(np.arccos(np.exp(-np.abs(theta))),wires=0),1)
    if theta>0:
        qml.PauliX(wires=1)
    qml.RX(-np.pi/2,wires=1)

def W(theta):
    qml.Rot(theta[0],theta[1],theta[2],wires=1)

dev = qml.device("default.qubit",wires=2,shots=None)
@qml.qnode(dev,interface="autograd")
def quantum_model(weights,x):
    for theta in weights[:-1]:       
        W(theta)
        Ux(x)
        Uimag(theta[-1])
    W(weights[-1])
    return qml.expval(qml.PauliZ(1)+qml.PauliZ(0)@qml.PauliZ(1))

weights = 2*np.pi*np.random.random(size=(2,4)) 
print(qml.draw(quantum_model)(weights,0))


