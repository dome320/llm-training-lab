import torch

x = torch.randn(4, 128, 768) 

# Select the first sequence
answer = x[0] 

# Select the first token of every sequence
answer = x[:, 0, :]

# Flatten the batch and sequence dimensions
answer = x.reshape((512, 768))

# Swap sequence and embedding dimensions
answer = x.transpose(1, 2)

# Average across the sequence dimension
answer = torch.mean(x, dim=1) 

# Multiply by a weight matrix of shape (768, 3072)
answer = x @ torch.randn(768, 3072)

# Split each embedding into 12 groups of 64 features
answer = x.reshape((4, 128, 12, 64))