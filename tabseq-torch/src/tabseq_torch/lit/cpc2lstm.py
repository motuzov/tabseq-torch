from enum import Enum, auto
from typing import Any, cast

import lightning as L
import torch
from lightning.pytorch.loggers import TensorBoardLogger
from torch.utils.tensorboard.writer import SummaryWriter
from torchmetrics.classification import (
    BinaryAUROC,
    BinaryAveragePrecision,
    BinaryPrecisionRecallCurve,
)

from tabseq_torch.dl import (
    CatColEmbeddingParams,
    ColumnsByType,
    ColumnType,
    PaddedTabBatch,
)
from tabseq_torch.nn.lstm import Attention, PoolingType, TabLSTM
from tabseq_torch.tab2sec import CatColumnsEncoder, NumColumnsEncoder, Tab2Seq
from tabseq_torch.nn.cpc import ContrastiveLoss


class LogPRMethod(Enum):
    add_figure = auto()
    add_pr_curve = auto()


class OptType(Enum):
    ADAM = auto()
    ADAMW = auto()


class LitContrastiveLSTM(L.LightningModule):
    def __init__(
        self,
        cat_enc_params: dict[str, CatColEmbeddingParams],
        h_size: int,
        columns_by_type: ColumnsByType,
        bidirectional: bool,
        pooling_type: PoolingType,
        attention: bool = False,
        pos_weight: float | None = None,
        lr: float = 1e-3,
        num_layers: int = 1,
        log_pr_with: LogPRMethod = LogPRMethod.add_pr_curve,
        opt_type: OptType = OptType.ADAM,
    ):
        super().__init__()
        self.opt_type = opt_type
        self.tab2sec = Tab2Seq(
            encoders=torch.nn.ModuleList([CatColumnsEncoder(cat_enc_params)])
        )
        self.save_hyperparameters()
        if ColumnType.NUM in columns_by_type:
            self.tab2sec.encoders.append(
                NumColumnsEncoder(num_dim=len(columns_by_type[ColumnType.NUM]))
            )

        self.lstm = TabLSTM(
            input_size=self.tab2sec.output_size,
            h_size=h_size,
            num_classes=0,
            attention=attention,
            pooling_type=pooling_type,
            bidirectional=bidirectional,
            num_layers=num_layers,
        )

        self.loss = ContrastiveLoss()

        self.lr = lr

        self._validation_step_num_batchs_checksum = 0
        self.log_pr_with: LogPRMethod = log_pr_with

    def _forward(self, batch: PaddedTabBatch) -> tuple[torch.Tensor, torch.Tensor]:
        e1_batch, e2_batch = self.tab2sec(batch)
        h1 = self.lstm(e1_batch, batch.lengths).squeeze(-1)
        h2 = self.lstm(e2_batch, batch.lengths).squeeze(-1)
        return h1, h2

    def training_step(self, batch: PaddedTabBatch, batch_idx):
        h1, h2 = self._forward(batch)
        loss = self.loss(h1, h2, batch.targets)
        batch_size = len(batch)
        self.log(
            "ContrastiveLoss",
            loss,
            on_epoch=True,
            on_step=True,
            prog_bar=True,
            batch_size=batch_size,
        )

        return loss

    def on_train_epoch_end(self): ...

    def validation_step(self, batch, batch_idx):
        # manage memory with self.trainer.val_check_interval
        h1, h2 = self._forward(batch)
        loss = self.loss(h1, h2, batch.targets)
        batch_size = len(batch)
        self.log(
            "ContrastiveLoss",
            loss,
            on_epoch=True,
            on_step=True,
            prog_bar=True,
            batch_size=batch_size,
        )

    def configure_optimizers(self) -> Any:

        match self.opt_type:
            case OptType.ADAM:
                return torch.optim.Adam(self.parameters(), lr=self.lr)
            case OptType.ADAMW:
                optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr)
                scheduler = {
                    "scheduler": torch.optim.lr_scheduler.ReduceLROnPlateau(
                        optimizer, mode="min", factor=0.5, patience=2
                    ),
                    "monitor": "train: bce_loss",
                    "interval": "epoch",
                }
                return {"optimizer": optimizer, "lr_scheduler": scheduler}

    def transfer_batch_to_device(
        self, batch, device: torch.device, dataloader_idx
    ) -> PaddedTabBatch:
        if isinstance(batch, PaddedTabBatch):
            batch.to(device)
        return batch
