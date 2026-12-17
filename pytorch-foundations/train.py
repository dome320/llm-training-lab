import torch
import torch.nn as nn

from model import DigitClassifier
from data import train_loader, test_loader

model = DigitClassifier()

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

epochs = 30

model.train()

for i in range(epochs): 

    total_loss = 0 

    for x_batch, y_batch in train_loader:
        optimizer.zero_grad() 
        output = model.forward(x_batch)
        loss = criterion.forward(output, y_batch)
        loss.backward() 
        optimizer.step()

        total_loss += loss.item() * x_batch.shape[0]

    avg_loss = total_loss / len(train_loader.dataset)

    print(f"Epoch {i+1}: Loss = {avg_loss:.4f}")    


model.eval()

correct = 0
total = 0

with torch.no_grad():
    for x_batch, y_batch in test_loader:
        output = model(x_batch)

        predictions = output.argmax(dim=1)
        correct += (predictions == y_batch).sum().item()
        total += y_batch.shape[0]

accuracy = correct / total * 100

print(f"Test accuracy: {accuracy:.2f}%")



    



        
