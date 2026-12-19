"""Model definitions matching both notebooks for optional live inference."""

from __future__ import annotations

import math
import re
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence

PAD_IDX = 0
UNK_IDX = 1
_TOKEN_RE = re.compile(r"[A-Za-z0-9']+|[!?.,;:]")


def clean_and_tokenize(text: str) -> List[str]:
    text = text.replace("\\n", " ").replace('\\"', '"').lower()
    return _TOKEN_RE.findall(text)


def encode_text(text: str, stoi: Dict[str, int], max_len: int = 256) -> tuple[torch.Tensor, torch.Tensor]:
    tokens = clean_and_tokenize(text)[:max_len]
    ids = [stoi.get(tok, UNK_IDX) for tok in tokens] or [UNK_IDX]
    input_ids = torch.tensor([ids], dtype=torch.long)
    lengths = torch.tensor([len(ids)], dtype=torch.long)
    return input_ids, lengths


# ---------------------------------------------------------------------------
# PyTorch Built-In Models (dl-seq-model-comparison.ipynb)
# ---------------------------------------------------------------------------
class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 1024, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x + self.pe[:, : x.size(1), :])


class FastRNNClassifier(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 128, hidden_size: int = 128, num_layers: int = 2,
                 num_classes: int = 5, dropout: float = 0.3, pad_idx: int = 0, bidirectional: bool = False) -> None:
        super().__init__()
        self.bidirectional = bidirectional
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.drop = nn.Dropout(dropout)
        self.rnn = nn.RNN(embed_dim, hidden_size, num_layers=num_layers, batch_first=True,
                          dropout=dropout if num_layers > 1 else 0.0, bidirectional=bidirectional)
        self.fc = nn.Linear(hidden_size * 2 if bidirectional else hidden_size, num_classes)

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        x = self.drop(self.embedding(input_ids))
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, h_n = self.rnn(packed)
        feat = torch.cat([h_n[-2], h_n[-1]], dim=-1) if self.bidirectional else h_n[-1]
        return self.fc(self.drop(feat))


class FastLSTMClassifier(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 128, hidden_size: int = 128, num_layers: int = 2,
                 num_classes: int = 5, dropout: float = 0.3, pad_idx: int = 0, bidirectional: bool = False) -> None:
        super().__init__()
        self.bidirectional = bidirectional
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(embed_dim, hidden_size, num_layers=num_layers, batch_first=True,
                            dropout=dropout if num_layers > 1 else 0.0, bidirectional=bidirectional)
        self.fc = nn.Linear(hidden_size * 2 if bidirectional else hidden_size, num_classes)

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        x = self.drop(self.embedding(input_ids))
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h_n, _) = self.lstm(packed)
        feat = torch.cat([h_n[-2], h_n[-1]], dim=-1) if self.bidirectional else h_n[-1]
        return self.fc(self.drop(feat))


class FastGRUClassifier(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 128, hidden_size: int = 128, num_layers: int = 2,
                 num_classes: int = 5, dropout: float = 0.3, pad_idx: int = 0, bidirectional: bool = False) -> None:
        super().__init__()
        self.bidirectional = bidirectional
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.drop = nn.Dropout(dropout)
        self.gru = nn.GRU(embed_dim, hidden_size, num_layers=num_layers, batch_first=True,
                          dropout=dropout if num_layers > 1 else 0.0, bidirectional=bidirectional)
        self.fc = nn.Linear(hidden_size * 2 if bidirectional else hidden_size, num_classes)

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        x = self.drop(self.embedding(input_ids))
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, h_n = self.gru(packed)
        feat = torch.cat([h_n[-2], h_n[-1]], dim=-1) if self.bidirectional else h_n[-1]
        return self.fc(self.drop(feat))


class FastTransformerClassifier(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 128, num_heads: int = 4, d_ff: int = 256,
                 num_layers: int = 2, num_classes: int = 5, max_len: int = 512, dropout: float = 0.3,
                 pad_idx: int = 0) -> None:
        super().__init__()
        self.pad_idx = pad_idx
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len=max_len, dropout=dropout)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=num_heads, dim_feedforward=d_ff,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(d_model, num_classes)

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        key_padding_mask = input_ids == self.pad_idx
        x = self.pos_enc(self.embedding(input_ids) * math.sqrt(self.d_model))
        x = self.encoder(x, src_key_padding_mask=key_padding_mask)
        x = self.norm(x)
        valid_mask = (~key_padding_mask).unsqueeze(-1).float()
        pooled = (x * valid_mask).sum(dim=1) / valid_mask.sum(dim=1).clamp(min=1.0)
        return self.fc(self.drop(pooled))


# ---------------------------------------------------------------------------
# From-Scratch Models (dl-seq-model-comparison_scratch.ipynb)
# ---------------------------------------------------------------------------
class ScratchRNNCell(nn.Module):
    def __init__(self, input_size: int, hidden_size: int) -> None:
        super().__init__()
        self.w_ih = nn.Linear(input_size, hidden_size)
        self.w_hh = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x_t: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.w_ih(x_t) + self.w_hh(h_prev))


class ScratchRNNClassifier(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 128, hidden_size: int = 128, num_layers: int = 2,
                 num_classes: int = 5, dropout: float = 0.3, pad_idx: int = 0) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.drop = nn.Dropout(dropout)
        self.fwd_cells = nn.ModuleList(
            [ScratchRNNCell(embed_dim if i == 0 else hidden_size, hidden_size) for i in range(num_layers)]
        )
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        x = self.drop(self.embedding(input_ids))
        bsz, seq_len, _ = x.shape
        h_states = [x.new_zeros(bsz, self.hidden_size) for _ in range(self.num_layers)]
        for t in range(seq_len):
            valid = (t < lengths).unsqueeze(-1)
            layer_in = x[:, t, :]
            for idx, cell in enumerate(self.fwd_cells):
                h_next = cell(layer_in, h_states[idx])
                h_states[idx] = torch.where(valid, h_next, h_states[idx])
                layer_in = h_states[idx]
        return self.fc(self.drop(h_states[-1]))


class ScratchLSTMCell(nn.Module):
    def __init__(self, input_size: int, hidden_size: int) -> None:
        super().__init__()
        self.w_ih = nn.Linear(input_size, 4 * hidden_size)
        self.w_hh = nn.Linear(hidden_size, 4 * hidden_size, bias=False)

    def forward(self, x_t: torch.Tensor, h_prev: torch.Tensor, c_prev: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        i_g, f_g, g_g, o_g = (self.w_ih(x_t) + self.w_hh(h_prev)).chunk(4, dim=-1)
        i, f, g, o = torch.sigmoid(i_g), torch.sigmoid(f_g), torch.tanh(g_g), torch.sigmoid(o_g)
        c_next = f * c_prev + i * g
        return o * torch.tanh(c_next), c_next


class ScratchLSTMClassifier(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 128, hidden_size: int = 128, num_layers: int = 2,
                 num_classes: int = 5, dropout: float = 0.3, pad_idx: int = 0) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.drop = nn.Dropout(dropout)
        self.fwd_cells = nn.ModuleList(
            [ScratchLSTMCell(embed_dim if i == 0 else hidden_size, hidden_size) for i in range(num_layers)]
        )
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        x = self.drop(self.embedding(input_ids))
        bsz, seq_len, _ = x.shape
        h_states = [x.new_zeros(bsz, self.hidden_size) for _ in range(self.num_layers)]
        c_states = [x.new_zeros(bsz, self.hidden_size) for _ in range(self.num_layers)]
        for t in range(seq_len):
            valid = (t < lengths).unsqueeze(-1)
            layer_in = x[:, t, :]
            for idx, cell in enumerate(self.fwd_cells):
                h_next, c_next = cell(layer_in, h_states[idx], c_states[idx])
                h_states[idx] = torch.where(valid, h_next, h_states[idx])
                c_states[idx] = torch.where(valid, c_next, c_states[idx])
                layer_in = h_states[idx]
        return self.fc(self.drop(h_states[-1]))


class ScratchGRUCell(nn.Module):
    def __init__(self, input_size: int, hidden_size: int) -> None:
        super().__init__()
        self.w_ih = nn.Linear(input_size, 3 * hidden_size)
        self.w_hh = nn.Linear(hidden_size, 3 * hidden_size)

    def forward(self, x_t: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        x_r, x_z, x_n = self.w_ih(x_t).chunk(3, dim=-1)
        h_r, h_z, h_n = self.w_hh(h_prev).chunk(3, dim=-1)
        r = torch.sigmoid(x_r + h_r)
        z = torch.sigmoid(x_z + h_z)
        n = torch.tanh(x_n + r * h_n)
        return (1.0 - z) * n + z * h_prev


class ScratchGRUClassifier(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 128, hidden_size: int = 128, num_layers: int = 2,
                 num_classes: int = 5, dropout: float = 0.3, pad_idx: int = 0) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.drop = nn.Dropout(dropout)
        self.fwd_cells = nn.ModuleList(
            [ScratchGRUCell(embed_dim if i == 0 else hidden_size, hidden_size) for i in range(num_layers)]
        )
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        x = self.drop(self.embedding(input_ids))
        bsz, seq_len, _ = x.shape
        h_states = [x.new_zeros(bsz, self.hidden_size) for _ in range(self.num_layers)]
        for t in range(seq_len):
            valid = (t < lengths).unsqueeze(-1)
            layer_in = x[:, t, :]
            for idx, cell in enumerate(self.fwd_cells):
                h_next = cell(layer_in, h_states[idx])
                h_states[idx] = torch.where(valid, h_next, h_states[idx])
                layer_in = h_states[idx]
        return self.fc(self.drop(h_states[-1]))


class ScratchMultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.w_q(x).view(bsz, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        k = self.w_k(x).view(bsz, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        v = self.w_v(x).view(bsz, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_k)
        scores = scores.masked_fill(~pad_mask.unsqueeze(1).unsqueeze(2), torch.finfo(scores.dtype).min)
        attn_weights = self.attn_drop(F.softmax(scores, dim=-1))
        context = (attn_weights @ v).transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.w_o(context)


class ScratchTransformerBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = ScratchMultiHeadSelfAttention(d_model, num_heads, dropout)
        self.drop1 = nn.Dropout(dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model)
        )
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        x = x + self.drop1(self.attn(self.ln1(x), pad_mask))
        x = x + self.drop2(self.ffn(self.ln2(x)))
        return x


class ScratchTransformerClassifier(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 128, num_heads: int = 4, d_ff: int = 256,
                 num_layers: int = 2, num_classes: int = 5, max_len: int = 512, dropout: float = 0.3,
                 pad_idx: int = 0) -> None:
        super().__init__()
        self.pad_idx = pad_idx
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len=max_len, dropout=dropout)
        self.blocks = nn.ModuleList(
            [ScratchTransformerBlock(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(d_model, num_classes)

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        pad_mask = input_ids != self.pad_idx
        x = self.pos_enc(self.embedding(input_ids) * math.sqrt(self.d_model))
        for block in self.blocks:
            x = block(x, pad_mask)
        x = self.norm(x)
        mask_f = pad_mask.unsqueeze(-1).float()
        pooled = (x * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        return self.fc(self.drop(pooled))


def load_checkpoint_auto(model_name: str, ckpt_path: str, vocab_size: int) -> tuple[nn.Module, str]:
    """Load a checkpoint saved by either the PyTorch built-in or From-Scratch notebook."""
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    is_scratch = any(k.startswith(("fwd_cells.", "blocks.")) for k in state.keys())
    if is_scratch:
        builders = {
            "rnn": ScratchRNNClassifier,
            "lstm": ScratchLSTMClassifier,
            "gru": ScratchGRUClassifier,
            "transformer": ScratchTransformerClassifier,
        }
        variant = "From-Scratch"
    else:
        builders = {
            "rnn": FastRNNClassifier,
            "lstm": FastLSTMClassifier,
            "gru": FastGRUClassifier,
            "transformer": FastTransformerClassifier,
        }
        variant = "PyTorch Built-In"

    model = builders[model_name](vocab_size=vocab_size)
    model.load_state_dict(state)
    model.eval()
    return model, variant
