import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from flash_attn import flash_attn_func


class PositionalEncoding(nn.Module):
    """Positional encoding using sine and cosine functions"""

    def __init__(self, d_model, max_len=5000, dropout=0.2):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class MultiHeadAttention(nn.Module):
    """Multi-head self-attention mechanism with optional Flash Attention and windowed attention"""

    def __init__(self, d_model, n_heads, dropout=0.2, use_flash_attn=False, window_size=None):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.use_flash_attn = use_flash_attn
        self.window_size = window_size  # None for full attention, tuple (left, right) for windowed

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)
        self.dropout_p = dropout

    def scaled_dot_product_attention(self, Q, K, V, mask=None):
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e4)
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        output = torch.matmul(attention_weights, V)
        return output

    def forward(self, x, mask=None):
        batch_size, seq_len, d_model = x.size()

        # Project to Q, K, V and reshape to [batch, seq_len, n_heads, d_k]
        Q = self.w_q(x).view(batch_size, seq_len, self.n_heads, self.d_k)
        K = self.w_k(x).view(batch_size, seq_len, self.n_heads, self.d_k)
        V = self.w_v(x).view(batch_size, seq_len, self.n_heads, self.d_k)

        if self.use_flash_attn and self.training:
            # Flash Attention expects [batch, seq_len, n_heads, d_k]
            if self.window_size is not None:
                # Windowed (local) attention
                # window_size should be a tuple (left_window, right_window)
                # For causal windowed attention: (window_size, 0)
                # For symmetric windowed: (window_size, window_size)
                if isinstance(self.window_size, int):
                    # If single int, use it for left window with causal (right=0)
                    window_size = (self.window_size, 0)
                else:
                    window_size = self.window_size

                attn_output = flash_attn_func(
                    Q, K, V,
                    dropout_p=self.dropout_p,
                    causal=True,
                    window_size=window_size
                )
            else:
                # Full causal attention
                attn_output = flash_attn_func(Q, K, V, dropout_p=self.dropout_p, causal=True)
        else:
            # Fallback to standard attention - transpose to [batch, n_heads, seq_len, d_k]
            Q = Q.transpose(1, 2)
            K = K.transpose(1, 2)
            V = V.transpose(1, 2)

            if mask is not None:
                # mask shape: [batch_size, 1, seq_len, seq_len] -> broadcast to heads
                mask = mask.expand(batch_size, self.n_heads, seq_len, seq_len)

            attn_output = self.scaled_dot_product_attention(Q, K, V, mask)
            attn_output = attn_output.transpose(1, 2)

        attn_output = attn_output.contiguous().view(batch_size, seq_len, d_model)
        output = self.w_o(attn_output)
        return output


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.2):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.linear2(self.dropout(F.relu(self.linear1(x))))


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.2, use_flash_attn=False, window_size=None):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, n_heads, dropout, use_flash_attn, window_size)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        attn_output = self.attention(x, mask)
        x = self.norm1(x + self.dropout(attn_output))
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))
        return x


class TransformerLM(nn.Module):
    def __init__(self, vocab_size, d_model=128, n_layers=4, n_heads=4, d_ff=512, max_seq_len=512, dropout=0.2, use_flash_attn=False, window_size=None):
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size

        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_seq_len, dropout)
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, dropout, use_flash_attn, window_size) for _ in range(n_layers)
        ])
        self.layer_norm = nn.LayerNorm(d_model)
        self.output_projection = nn.Linear(d_model, vocab_size)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0, std=0.02)

    def create_causal_mask(self, seq_len, device):
        mask = torch.tril(torch.ones(seq_len, seq_len, device=device))
        return mask.unsqueeze(0).unsqueeze(0)

    def forward(self, x, mask=None):
        batch_size, seq_len = x.size()
        if mask is None:
            attn_mask = self.create_causal_mask(seq_len, x.device)
        else:
            if mask.dim() == 2:
                pad_mask = mask.unsqueeze(1).unsqueeze(2)  # [batch, 1, 1, seq_len]
            elif mask.dim() == 3:
                pad_mask = mask.unsqueeze(1)  # [batch, 1, seq_len, seq_len]
            elif mask.dim() == 4:
                pad_mask = mask
            else:
                raise ValueError(f"Unsupported attention mask dimensions: {mask.shape}")

            pad_mask = pad_mask.to(x.device)
            causal_mask = self.create_causal_mask(seq_len, x.device)
            attn_mask = causal_mask * pad_mask

        x = self.token_embedding(x) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)

        for block in self.transformer_blocks:
            x = block(x, attn_mask)

        x = self.layer_norm(x)
        logits = self.output_projection(x)
        return logits

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
