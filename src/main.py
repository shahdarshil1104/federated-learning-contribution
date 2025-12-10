import argparse
import yaml

from .data_utils.cifar_loader import get_cifar10_dataloaders
from .training.trainer import federated_training
from .federated.contribution_loo import contribution_estimation_loo
from .utils.device import get_device


def parse_args():
    """
    Parse command-line arguments.

    Usage examples:
        python -m src.main
        python -m src.main --config config/baseline.yaml
        python -m src.main --config config/more_rounds.yaml
    """
    parser = argparse.ArgumentParser(description="Federated Learning Runner")
    parser.add_argument(
        "--config",
        type=str,
        default="config/baseline.yaml",
        help="Path to YAML configuration file (default: config/baseline.yaml)",
    )
    return parser.parse_args()


def main():
    # 1) Parse CLI args and load config
    args = parse_args()

    print(f"\n📄 Loading config from: {args.config}")
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    print("\nLoaded config:")
    for k, v in config.items():
        print(f"  {k}: {v}")

    # 2) Get device (CPU / CUDA / MPS)
    device = get_device()
    print(f"\n💻 Using device: {device}\n")

    # 3) Load CIFAR-10 and create client loaders
    client_loaders, test_loader = get_cifar10_dataloaders(
        batch_size=config["batch_size"],
        num_clients=config["num_clients"],
        noniid=config["noniid"],
        alpha=config["alpha"],
    )

    print(f"\n✅ Data loaded: {len(client_loaders)} clients.")
    for i, loader in enumerate(client_loaders):
        print(f"  Client {i}: {len(loader.dataset)} samples")

    # 4) Run federated training
    print("\n🚀 Starting federated training...\n")
    model, history = federated_training(
        client_loaders=client_loaders,
        test_loader=test_loader,
        device=device,
        num_rounds=config["num_rounds"],
        local_epochs=config["local_epochs"],
        lr=config["lr"],
    )

    print("\n📈 Test accuracy history (per round):")
    for r, acc in history.items():
        print(f"  Round {r+1}: {acc:.4f}")

    # 5) Optional: Contribution estimation (LOO)
    if config.get("compute_contributions", False):
        print("\n🧮 Running Leave-One-Out (LOO) contribution estimation...")
        contributions = contribution_estimation_loo(
            client_loaders=client_loaders,
            test_loader=test_loader,
            device=device,
            num_rounds=config["num_rounds"],
            local_epochs=config["local_epochs"],
            lr=config["lr"],
        )

        print("\n🎯 Final LOO Contribution Scores (higher = more important):")
        for cid, contrib in contributions.items():
            print(f"  Client {cid}: {contrib:.4f}")
    else:
        print("\nℹ️ Skipping contribution estimation (compute_contributions = False in config).")


if __name__ == "__main__":
    main()
