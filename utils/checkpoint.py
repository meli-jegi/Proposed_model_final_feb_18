import torch

def save_checkpoint(path, epoch, model, optimizer, scheduler, best_val_acc):
    torch.save({
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "best_val_acc": best_val_acc
    }, path)
