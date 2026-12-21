import lightning as L
import torch
from torchmetrics.classification import MulticlassAccuracy

from tabseq_torch.dl import (
    CatColEmbeddingParams,
    TypeColumns,
    ColumnType,
    PaddedTabBatch,
)
from tabseq_torch.nn.lstm import PoolingType, LSTMWithPooling, default_lstm_pooling_cfg
from tabseq_torch.tab2sec import CatColumnsEncoder, Encoder, NumColumnsEncoder, Tab2Seq


class LitMulticlassTabLSTM(L.LightningModule):
    def __init__(
        self,
        cat_enc_params: dict[str, CatColEmbeddingParams],
        h_size,
        num_classes,
        columns_by_type: TypeColumns,
        num_layers: int,
        lr=1e-3,
        weight_decay_rate=0.001,
    ):
        super().__init__()
        self._weight_decay_rate = weight_decay_rate
        encoders: list[Encoder] = [CatColumnsEncoder(cat_enc_params)]
        if ColumnType.NUM in columns_by_type:
            encoders.append(
                NumColumnsEncoder(num_dim=len(columns_by_type[ColumnType.NUM]))
            )
        self.tab2sec = Tab2Seq(encoders)

        self.lstm = LSTMWithPooling(
            input_size=self.tab2sec.output_size,
            h_size=h_size,
            cfg=default_lstm_pooling_cfg,
            num_layers=num_layers,
        )
        self.h2s = torch.nn.Linear(
            in_features=self.lstm.h_size, out_features=num_classes
        )
        self.loss = torch.nn.CrossEntropyLoss()
        self.lr = lr
        self.accuracy = MulticlassAccuracy(num_classes=num_classes, average="micro")

    def _forward(self, batch: PaddedTabBatch):
        rnn_batch: torch.Tensor = self.tab2sec(batch)
        h = self.lstm(rnn_batch, batch.lengths)
        s = self.h2s(h)
        loss = self.loss(s, batch.targets)
        acc = self.accuracy(s, batch.targets)
        return loss, acc

    def training_step(self, batch: PaddedTabBatch, batch_idx):
        # training_step defines the train loop.
        loss3, acc4 = self._forward(batch)
        metrics = {"acc11": acc4, "cross_entr111": loss3}

        self.log_dict(
            dictionary=metrics,
            on_epoch=True,
            on_step=True,
            batch_size=len(batch),
            prog_bar=True,
        )

        return loss3

    def validation_step(self, batch, batch_idx):
        loss, acc = self._forward(batch)
        metrics = {"val_acc": acc, "val_cross_entr": loss}
        self.log_dict(
            dictionary=metrics, on_epoch=True, batch_size=len(batch), prog_bar=True
        )

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(), lr=self.lr, weight_decay=self._weight_decay_rate
        )
        return optimizer

    def transfer_batch_to_device(
        self, batch, device: torch.device, dataloader_idx
    ) -> PaddedTabBatch:
        if isinstance(batch, PaddedTabBatch):
            # move all tensors in your custom data structure to the device
            batch.to(device)
        return batch
