import torch
import torch.nn as nn

def evaluate(model, loader, device):
    model.eval()
    model.to(device)

    correct, total = 0, 0
    criterion = nn.CrossEntropyLoss()
    running_loss = 0

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            outputs = model(x)
            loss = criterion(outputs, y)
            running_loss += loss.item()

            _, predicted = outputs.max(1)
            correct += predicted.eq(y).sum().item()
            total += y.size(0)

    return running_loss / len(loader), correct / total
