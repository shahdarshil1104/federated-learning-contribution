from src.federated.local_training import local_train
from src.federated.fedavg import fedavg
from src.federated.evaluation import evaluate
from src.models.cnn import SimpleCNN
import copy
from tqdm import tqdm
import torch

def federated_training(client_loaders, test_loader, device, num_rounds, local_epochs, lr):

    model = SimpleCNN()
    test_history = {}

    for r in range(num_rounds):
        print(f"\n--- Round {r+1}/{num_rounds} ---")

        local_states = []
        weights = []

        for cid, loader in enumerate(client_loaders):
            print(f"  Client {cid} training...")
            local_model = copy.deepcopy(model)
            updated_state = local_train(local_model, loader, device, local_epochs, lr)
            local_states.append(updated_state)
            weights.append(len(loader.dataset))

        aggregated_state = fedavg(local_states, weights)
        model.load_state_dict(aggregated_state)

        test_loss, test_acc = evaluate(model, test_loader, device)
        test_history[r] = test_acc

        print(f"  Test accuracy after round {r+1}: {test_acc:.4f}")

    return model, test_history
