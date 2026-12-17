"""Compare frozen and fully trainable ImageNet ResNet-18 on five CIFAR-10 classes."""
import argparse
import copy
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import CIFAR10
from torchvision.models import ResNet18_Weights, resnet18

SEED = 42
CLASSES = (2, 3, 4, 5, 7)  # bird, cat, deer, dog, horse in official CIFAR-10 order
STRATEGIES = ("linear_probe", "fine_tune", "fine_tune_augmented")


class Images(Dataset):
    def __init__(self, dataset, indices, transform):
        self.dataset, self.indices, self.transform = dataset, indices, transform

    def __getitem__(self, position):
        index = int(self.indices[position])
        image, label = self.dataset[index]
        return self.transform(image), CLASSES.index(label), index

    def __len__(self):
        return len(self.indices)


def stratified_indices(train, test):
    rng = np.random.default_rng(SEED)
    train_labels, test_labels = np.array(train.targets), np.array(test.targets)
    learn, valid, final = [], [], []
    for label in CLASSES:
        order = rng.permutation(np.flatnonzero(train_labels == label))
        learn.extend(order[:40])
        valid.extend(order[40:65])
        final.extend(rng.permutation(np.flatnonzero(test_labels == label))[:150])
    return np.sort(learn), np.sort(valid), np.sort(final)


def epoch(model, loader, device, optimizer=None, frozen=False):
    training = optimizer is not None
    model.train(training)
    if training and frozen:
        model.eval()
        model.fc.train()
    criterion = nn.CrossEntropyLoss()
    losses, correct, size, observations = 0., 0, 0, []
    with torch.set_grad_enabled(training):
        for image, truth, indices in loader:
            image, truth = image.to(device), truth.to(device)
            if training:
                optimizer.zero_grad()
            scores = model(image)
            loss = criterion(scores, truth)
            if training:
                loss.backward()
                optimizer.step()
            probability, predicted = scores.detach().softmax(dim=1).max(dim=1)
            losses += float(loss.detach()) * len(image)
            correct += int((predicted == truth).sum().item())
            size += len(image)
            if not training:
                observations.extend(zip(indices.tolist(), truth.tolist(), predicted.tolist(), probability.tolist()))
    return {"loss": losses / size, "accuracy": correct / size}, observations


def run(data, output, device, epochs, weights_file=None, download=False):
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    source = CIFAR10(data, train=True, download=download)
    heldout = CIFAR10(data, train=False, download=download)
    learn, valid, test = stratified_indices(source, heldout)
    normal = transforms.Compose([transforms.Resize((96, 96), antialias=True), transforms.ToTensor(),
                                 transforms.Normalize((.485,.456,.406), (.229,.224,.225))])
    augmented = transforms.Compose([transforms.Resize((96, 96), antialias=True),
                                     transforms.RandomHorizontalFlip(),
                                     transforms.RandomAffine(12, translate=(.08,.08), scale=(.9, 1.1)),
                                     transforms.ColorJitter(brightness=.25, contrast=.2),
                                     transforms.ToTensor(),
                                     transforms.Normalize((.485,.456,.406), (.229,.224,.225))])
    if weights_file is None:
        template = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    else:
        template = resnet18(weights=None)
        template.load_state_dict(torch.load(weights_file, map_location="cpu", weights_only=True))
    template.fc = nn.Linear(template.fc.in_features, len(CLASSES))
    output.mkdir(parents=True, exist_ok=True)
    names = [source.classes[i] for i in CLASSES]
    results, candidate_errors = {}, {}
    validation = DataLoader(Images(source, valid, normal), batch_size=64)
    testing = DataLoader(Images(heldout, test, normal), batch_size=64)
    for strategy in STRATEGIES:
        torch.manual_seed(SEED)
        frozen = strategy == "linear_probe"
        model = copy.deepcopy(template).to(device)
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(not frozen or name.startswith("fc."))
        transforms_train = augmented if strategy.endswith("augmented") else normal
        loader = DataLoader(Images(source, learn, transforms_train), batch_size=32, shuffle=True,
                            generator=torch.Generator().manual_seed(SEED))
        optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                                      lr=.003 if frozen else .00035, weight_decay=1e-3)
        history, best = [], None
        for step in range(epochs):
            training, _ = epoch(model, loader, device, optimizer, frozen)
            validation_result, _ = epoch(model, validation, device)
            history.append({"epoch": step+1, "train": training, "validation": validation_result})
            if best is None or validation_result["loss"] < best[0]:
                best = (validation_result["loss"], step + 1,
                        {key: value.detach().cpu().clone() for key, value in model.state_dict().items()})
            print(f"{strategy} epoch={step+1} validation accuracy={validation_result['accuracy']:.3f}", flush=True)
        model.load_state_dict(best[2])
        test_result, observed = epoch(model, testing, device)
        results[strategy] = {"best_epoch": best[1], "best_validation_loss": best[0],
                             "test": test_result, "history": history}
        candidate_errors[strategy] = [obs for obs in observed if obs[1] != obs[2]]
    selected = min(results, key=lambda strategy: results[strategy]["best_validation_loss"])
    # Pick 30 mistakes deterministically, treating the resulting count as a review sample.
    chosen = sorted(candidate_errors[selected], key=lambda obs: (-obs[3], obs[0]))[:30]
    if len(chosen) < 30:
        raise RuntimeError("Not enough test errors for the required 30-case review.")
    with (output / "image_error_candidates.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["cifar_test_index", "actual", "predicted", "confidence"])
        writer.writerows((index, names[truth], names[pred], f"{confidence:.4f}")
                         for index, truth, pred, confidence in chosen)
    fig, axes = plt.subplots(5, 6, figsize=(13, 10), layout="constrained")
    for ax, (index, actual, predicted, confidence) in zip(axes.flat, chosen):
        ax.imshow(heldout.data[index], interpolation="nearest")
        ax.set_title(f"{index}: {names[actual]} > {names[predicted]}\nconfidence {confidence:.2f}", fontsize=8)
        ax.axis("off")
    fig.suptitle(f"30 reviewed candidates  /  {selected}")
    fig.savefig(output / "image_error_gallery.png", dpi=155)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(STRATEGIES), figsize=(12, 4), sharey=True, layout="constrained")
    for ax, (name, result) in zip(axes, results.items()):
        for part in ("train", "validation"):
            ax.plot([row["epoch"] for row in result["history"]],
                    [row[part]["loss"] for row in result["history"]], marker=".", label=part.title())
        ax.axvline(result["best_epoch"], ls=":", color="#888888")
        ax.set(title=name.replace("_", " "), xlabel="Epoch", ylabel="Cross-entropy loss")
        ax.legend()
    fig.savefig(output / "image_learning_curves.png", dpi=145)
    plt.close(fig)
    (output / "image_metrics.json").write_text(json.dumps({
        "seed": SEED, "classes": names, "train_rows": len(learn), "validation_rows": len(valid),
        "test_rows": len(test), "device": str(device), "selected_for_review": selected,
        "strategies": results}, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("reports"))
    parser.add_argument("--device", default="cpu", choices=("cpu","mps","cuda"))
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--weights-file", type=Path)
    parser.add_argument("--download", action="store_true", help="Download the CIFAR-10 archive if absent.")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    run(args.data, args.output, torch.device(args.device), args.epochs, args.weights_file, args.download)
