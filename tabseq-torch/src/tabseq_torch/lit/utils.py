from lightning.pytorch.callbacks import ModelCheckpoint


def create_model_ckpt_callback(
    checkpoints_dir, every_n_train_steps=0, every_n_epochs=0
) -> ModelCheckpoint | None:
    if every_n_epochs > 0:
        return ModelCheckpoint(
            dirpath=checkpoints_dir,
            filename="model-{epoch:02d}",
            every_n_epochs=5,  # Save every 5 epochs
            save_top_k=-10,  # Keep all saved checkpoints (do not overwrite)
        )
    if every_n_train_steps > 0:
        return ModelCheckpoint(
            dirpath="checkpoints/",
            filename="model-{epoch:02d}-{step}",
            every_n_train_steps=500,  # Save every 500 training steps
            save_top_k=-10,  # Keep all checkpoints (use >1 to keep top k, or 1 for only the latest)
        )
    return None


def ckpt_path(checkpoints_dir: str) -> str:
    return ""
