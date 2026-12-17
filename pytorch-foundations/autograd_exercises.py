import torch

# Exercise A: Single-neuron verification
def exercise_a():
    x = 2
    y = 1 

    w = torch.tensor(0.5, requires_grad=True) 
    b = torch.tensor(-1.0, requires_grad=True) 

    z = x * w + b

    a = torch.sigmoid(z)

    loss = (a - y) ** 2
    loss.backward()

    print(w.grad)
    print(b.grad)

# Exercise B: Branching computational graph
def exercise_b():
    # f`(x) = 2x + 3x^2
    # f`(x) = 16

    x = torch.tensor(2.0, requires_grad=True) 
    loss = (x) ** 2 + (x) ** 3
    loss.backward()

    print(x.grad)

# Exercise C: Gradient accumulation
def exercise_c():
    x = torch.tensor(3.0, requires_grad=True)

    loss = x ** 2 
    loss.backward() 
    print(x.grad)

    loss = x ** 2
    loss.backward() 
    print(x.grad)

    x.grad.zero_() 

    loss = x ** 2
    loss.backward() 
    print(x.grad)

exercise_c()



