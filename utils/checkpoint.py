"""Strict loading for original and release checkpoints."""

from pathlib import Path
import torch


def load_weights(model, checkpoint):
    """Map historical module names and strictly load CM-SDFNet parameters."""
    state = checkpoint
    for key in ("model_state_dict", "state_dict", "model"):
        if key in checkpoint:
            state = checkpoint[key]
            break
    clean = {}
    for key, value in state.items():
        name = key.removeprefix("module.")
        for old, new in (
            ("mod1_l", "cgefm_l"),
            ("mod2_l", "sadbct_l"),
            ("mod3_l", "reconstruction_l"),
        ):
            if name.startswith(old):
                name = new + name[len(old) :]
                break
        if name in clean:
            raise ValueError(f"Duplicate parameter: {name}")
        clean[name] = value
    model.load_state_dict(clean, strict=True)


def save_checkpoint(
    path, model, optimizer, scheduler, epoch, best_loss, settings, best_scores=None
):
    """Atomically save model and training states for resumption."""
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    torch.save(
        dict(
            model_state_dict=model.state_dict(),
            optimizer_state_dict=optimizer.state_dict(),
            scheduler_state_dict=scheduler.state_dict(),
            epoch=epoch,
            best_val_loss=best_loss,
            settings=settings,
            best_scores=best_scores,
        ),
        temporary,
    )
    temporary.replace(path)
