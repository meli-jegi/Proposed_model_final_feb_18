import torch


def evaluate(model, loader, device, criterion, threshold=0.5):
    model.eval()

    loss_sum, correct, total = 0.0, 0, 0
    preds_all = []
    labels_all = []
    probs_all = []

    with torch.no_grad():
        for x, y, _ in loader:
            x, y = x.to(device), y.to(device)

            logits = model(x)[0]
            loss = criterion(logits, y)

            loss_sum += loss.item() * x.size(0)

            # softmax probabilities for positive class
            probs = torch.softmax(logits, dim=1)[:, 1]

            # threshold-based prediction
            preds = (probs >= threshold).long()

            correct += (preds == y).sum().item()
            total += y.size(0)

            preds_all.append(preds.cpu())
            labels_all.append(y.cpu())
            probs_all.append(probs.cpu())

    avg_loss = loss_sum / max(total, 1)
    acc = correct / max(total, 1)

    return (
        avg_loss,
        acc,
        torch.cat(preds_all),
        torch.cat(labels_all),
        torch.cat(probs_all),   # <-- for CSV / analysis
    )
