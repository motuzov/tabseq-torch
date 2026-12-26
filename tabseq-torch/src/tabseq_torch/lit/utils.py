from pathlib import Path
from lightning.pytorch.callbacks import ModelCheckpoint


class CkptMng:
    def __init__(self, log_dir):
        self._log_dir = log_dir

    @property
    def checkpoints_dir(
        self,
    ) -> str:
        return f"{self._log_dir}/checkpoints"

    def create_model_ckpt_callback(
        self, every_n_train_steps=0, every_n_epochs=0
    ) -> ModelCheckpoint | None:
        dirpath = self.checkpoints_dir
        if every_n_epochs > 0:
            return ModelCheckpoint(
                dirpath=dirpath,
                filename="model-{epoch:02d}",
                every_n_epochs=every_n_epochs,  # Save every 5 epochs
                save_top_k=-1,  # Keep all saved checkpoints (do not overwrite)
            )
        elif every_n_train_steps > 0:
            return ModelCheckpoint(
                dirpath=dirpath,
                filename="model-{epoch:02d}-{step}",
                every_n_train_steps=every_n_train_steps,  # Save every 500 training steps
                save_top_k=-1,  # Keep all checkpoints (use >1 to keep top k, or 1 for only the latest)
            )
        return None

    def checkpoints_ls(self):
        checkpoints_path = Path(self.checkpoints_dir)
        if not checkpoints_path.exists():
            return
        for ckpt_path in Path(self.checkpoints_dir).iterdir():
            print(ckpt_path.stem)

    def ckpt_path(self, filename: str | None = None) -> str | None:
        max_step = 0
        if filename is None:
            checkpoints_dir_path = Path(self.checkpoints_dir)
            if not checkpoints_dir_path.exists():
                return None
            for p in checkpoints_dir_path.iterdir():
                filename_ = p.stem
                step = int(filename_.split("step=")[1])
                if max_step < step:
                    filename = filename_
                    max_step = step
        ckpt_path_ = f"{self.checkpoints_dir}/{filename}.ckpt"
        if not Path(ckpt_path_).exists():
            return None
        return ckpt_path_


class CfgMng:
    def __init__(self, log_dir):
        self._log_dir = log_dir
        # read cfg by ckpt
        # TensorBoardLogger version="exp_baseline_v1",  # Displays as v_num=exp_baseline_v1
        # so version=f"{model_config}_{training_opt_params}" in log_dir ckpt congfig