"""TabLSTM unit test
The tests flow(logic):
    1. test the module with non-padded batchs
    2. compare non-padded one-row outputs with padded batch outputs

"""

import pytest
import torch
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence
from tabseq_torch.nn import TabLSTM, ContextAwarenessType, Attention
from tabseq_torch.dl.types import ColTensor


@pytest.fixture
def seqs_lengths_insize() -> tuple[list[ColTensor], torch.Tensor, int]:
    input_size = 4
    lengths = [1, 2, 3]
    seqs = [torch.randn(len_, input_size) for len_ in lengths]
    return seqs, torch.tensor(lengths), input_size


def _model(
    context_awareness,
    bidirectional,
    input_size=6,
    h_size=5,
    num_classes=3,
):
    torch.manual_seed(0)
    model = TabLSTM(
        input_size=input_size,
        h_size=h_size,
        num_classes=num_classes,
        context_awareness=context_awareness,
        bidirectional=bidirectional,
        num_layers=2,
    )
    return model.eval()


@pytest.mark.parametrize("bidirectional", [False, True])
@pytest.mark.parametrize("attention", [False, True])
def test_TabLSTM(bidirectional, attention):
    """
    non-padded batchs step:
    The test pass lengths = None  in forward to test the module with a non-padded batch
    """
    input_size = 128
    h_size = 64
    num_classes = 2
    seq_len = 50
    batch_size = 30

    inputs = torch.ones(batch_size, seq_len, input_size)

    lstm = TabLSTM(
        input_size=input_size,
        h_size=h_size,
        num_classes=num_classes,
        bidirectional=bidirectional,
        num_layers=1,
    )

    outputs = lstm(inputs, lengths=None)
    assert outputs.shape == (batch_size, num_classes)


def test_att():
    batch = 3
    i_size = 10
    sl = 5
    h_size = 4
    in_ = torch.rand(batch, sl, i_size)
    num_layers = 2
    lstm = torch.nn.LSTM(
        input_size=i_size, hidden_size=h_size, num_layers=num_layers, batch_first=True
    )
    ho_t, _ = lstm(in_)
    att = Attention(h_size=h_size, bidirectional=False)
    actx = att(ho_t)
    assert actx.shape == torch.Size([3, 4])


def test_att_with_bidir_lstm():
    """
    Bidirectional LSTM with attention without adding in the batch
    """
    batch_size = 3
    i_size = 10
    sl = 5
    h_size = 4
    batch = torch.rand(batch_size, sl, i_size)
    num_layers = 2
    bidirectional = True
    # the flow under the hood of TabLSTM
    torch.manual_seed(0)
    lstm_bd = torch.nn.LSTM(
        input_size=i_size,
        hidden_size=h_size,
        num_layers=num_layers,
        batch_first=True,
        bidirectional=bidirectional,
    )
    # input_token_features = in_[batch_idx][token_idx]
    assert batch.shape == torch.Size([3, 5, 10])  # B x L x I
    lstm_h_t, _ = lstm_bd(batch)
    # At each time step, the forward and backward hidden states are concatenated along the last dimension
    assert lstm_h_t.shape == torch.Size([3, 5, 8])  # B x L x 2*H
    assert lstm_h_t.shape[-1] == 2 * h_size
    att = Attention(h_size=h_size, bidirectional=bidirectional)
    expected_ho_t = att(lstm_h_t)
    assert att.out_featurs == h_size * 2
    assert expected_ho_t.shape == torch.Size([3, 8])  # B x 2*H

    # setting num_classes=0 switching of the h2o(h) linear layer
    tab_lstm_bd = _model(
        context_awareness=ContextAwarenessType.ATT,
        bidirectional=True,
        input_size=i_size,
        h_size=h_size,
        num_classes=0,
    )
    tab_lstm_ho_t = tab_lstm_bd(batch)
    torch.testing.assert_close(tab_lstm_ho_t, expected_ho_t.squeeze(0))


def test_att_with_bidir_tb_lstm():
    """
    Bidirectional TabLSTM with attention without adding in the batch
    """
    batch = 3
    i_size = 10
    sl = 5
    h_size = 4
    in_ = torch.rand(batch, sl, i_size)
    num_layers = 2
    bidirectional = True
    lstm_bd = torch.nn.LSTM(
        input_size=i_size,
        hidden_size=h_size,
        num_layers=num_layers,
        batch_first=True,
        bidirectional=bidirectional,
    )
    # input_token_features = in_[batch_idx][token_idx]
    assert in_.shape == torch.Size([3, 5, 10])  # B x L x S
    ho_t, _ = lstm_bd(in_)
    assert ho_t.shape == torch.Size([3, 5, 8])  # B x L x S
    att = Attention(h_size=h_size, bidirectional=bidirectional)
    a = att(ho_t)
    assert att.out_featurs == h_size * 2
    assert a.shape == torch.Size([3, 8])  # B x S


@pytest.mark.parametrize(
    "context_awareness",
    [
        ContextAwarenessType.AVG,
        ContextAwarenessType.LAST,
        ContextAwarenessType.ATT,
    ],
)
@pytest.mark.parametrize("bidirectional", [False, True])
def test_TabLSTM_input_padded_batch(
    seqs_lengths_insize, context_awareness, bidirectional
):
    seqs, lengths, input_size = seqs_lengths_insize

    tab_lstm = _model(context_awareness, bidirectional, input_size=input_size)

    padded = pad_sequence(seqs, batch_first=True, padding_value=0.0)
    o = tab_lstm(padded, lengths)
    for t, seq in enumerate(seqs):
        o_t = tab_lstm(seq.unsqueeze(0))
        torch.testing.assert_close(o[t], o_t.squeeze(0))
