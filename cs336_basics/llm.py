from torch import nn, Tensor
import torch
import math
from jaxtyping import Bool, Float

from torch.types import Device
from einops import einsum, rearrange


class Linear(nn.Module):
    def __init__(
        self, in_features: int, out_features: int, device: Device | None = None, dtype: torch.dtype | None = None
    ) -> None:
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.device = device
        self.dtype = dtype

        weights = torch.empty(out_features, in_features, dtype=dtype, device=device)
        std = math.sqrt(2 / (self.in_features + self.out_features))
        nn.init.trunc_normal_(weights, mean=0, std=std, a=-3 * std, b=3 * std)
        self.weights = nn.Parameter(weights)

    def forward(self, x: Tensor) -> Tensor:
        return einsum(self.weights, x, "out_dim in_dim, ... in_dim -> ... out_dim")


class Embedding(nn.Module):
    def __init__(
        self, num_embeddings: int, embedding_dim: int, device: Device | None = None, dtype: torch.dtype | None = None
    ) -> None:
        super().__init__()

        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.device = device
        self.dtype = dtype

        embeddings = torch.empty(num_embeddings, embedding_dim, device=device, dtype=dtype)
        nn.init.trunc_normal_(embeddings, mean=0, std=1, a=-3, b=3)
        self.embeddings = nn.Parameter(embeddings)

    def forward(self, token_ids: Tensor) -> Tensor:
        return self.embeddings[token_ids]


class RMSNorm(nn.Module):
    def __init__(
        self, d_model: int, eps: float = 1e-5, device: Device | None = None, dtype: torch.dtype | None = None
    ) -> None:
        super().__init__()

        self.d_model = d_model
        self.eps = eps
        self.device = device
        self.dtype = dtype

        gains = torch.ones(d_model, device=device, dtype=dtype)
        self.gains = nn.Parameter(gains)

    def forward(self, x: Tensor) -> Tensor:
        in_dtype = x.dtype
        x = x.to(torch.float32)

        rms = (x.pow(2).mean(dim=-1, keepdim=True) + self.eps).sqrt()
        res = (x / rms) * self.gains

        return res.to(in_dtype)


class PositionWiseFeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, device: Device | None = None, dtype: torch.dtype | None = None) -> None:
        super().__init__()
        std = math.sqrt(2 / (d_ff + d_model))

        weights1 = torch.empty(d_ff, d_model, device=device, dtype=dtype)
        nn.init.trunc_normal_(weights1, mean=0, std=std, a=-3 * std, b=3 * std)
        self.weights1 = nn.Parameter(weights1)

        weights2 = torch.empty(d_model, d_ff, device=device, dtype=dtype)
        nn.init.trunc_normal_(weights2, mean=0, std=std, a=-3 * std, b=3 * std)
        self.weights2 = nn.Parameter(weights2)

        weights3 = torch.empty(d_ff, d_model, device=device, dtype=dtype)
        nn.init.trunc_normal_(weights3, mean=0, std=std, a=-3 * std, b=3 * std)
        self.weights3 = nn.Parameter(weights3)

    def forward(self, x: Tensor) -> Tensor:
        presilu = einsum(self.weights1, x, "d_ff d_model, ... d_model -> ... d_ff")
        silu = nn.functional.sigmoid(presilu) * presilu
        gated = einsum(self.weights3, x, "d_ff d_model, ... d_model -> ... d_ff")
        return einsum(self.weights2, silu * gated, "d_model d_ff, ... d_ff -> ... d_model")


class RotaryPositionalEmbedding(nn.Module):
    sin_values: Float[Tensor, "max_seq_len d_k_half"]
    cos_values: Float[Tensor, "max_seq_len d_k_half"]

    def __init__(self, theta: float, d_k: int, max_seq_len: int, device: Device | None = None) -> None:
        super().__init__()

        self.theta = theta
        self.d_k = d_k
        self.max_seq_len = max_seq_len
        self.device = device

        max_k = torch.arange(self.d_k // 2)
        max_i = torch.arange(self.max_seq_len)

        theta_i, theta_k = torch.meshgrid(max_i, max_k, indexing="ij")
        thetas = theta_i / torch.pow(theta, (2 * theta_k / self.d_k))
        self.register_buffer("sin_values", torch.sin(thetas), persistent=False)
        self.register_buffer("cos_values", torch.cos(thetas), persistent=False)

    def forward(
        self, x: Float[Tensor, "... seq_len d_k"], token_positions: Float[Tensor, "... seq_len"]
    ) -> Float[Tensor, "... seq_len d_k"]:
        sin = self.sin_values[token_positions]
        cos = self.cos_values[token_positions]

        first_half = x[..., 0::2]  # (... seq_len, d_k//2) — even indices
        second_half = x[..., 1::2]  # (... seq_len, d_k//2) — odd indices

        rotated_first_half = first_half * cos - second_half * sin
        rotated_second_half = first_half * sin + second_half * cos

        return rearrange(
            torch.stack([rotated_first_half, rotated_second_half], dim=-1), "... d_half two -> ... (d_half two)"
        )


def softmax(x: Tensor, dim: int, temp: float = 1.0) -> Tensor:
    exps = (x - torch.max(x, dim=dim, keepdim=True).values / temp).exp()
    return exps / exps.sum(dim=dim, keepdim=True)


def scaled_dot_product_attention(
    query: Float[Tensor, "... n dim_k"],
    key: Float[Tensor, "... m dim_k"],
    value: Float[Tensor, "... m dim_v"],
    mask: Bool[Tensor, "n m"] | None = None,
):
    dim_k = query.shape[-1]
    qk = einsum(query, key, "... n dim_k, ... m dim_k -> ... n m")
    scaled_qk = qk / math.sqrt(dim_k)
    if mask is not None:
        scaled_qk = scaled_qk.masked_fill(~mask, -torch.inf)
    return einsum(softmax(scaled_qk, dim=-1), value, "... n m, ... m dim_v -> ... n dim_v")


class MultiheadSelfAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        theta: float | None = None,
        max_seq_len: int | None = None,
        device: Device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.device = device
        self.dtype = dtype

        self.d_v = d_model // num_heads
        self.d_k = d_model // num_heads

        if theta and max_seq_len:
            self.rope = RotaryPositionalEmbedding(theta, self.d_k, max_seq_len, device=device)
        self.output_weights = nn.Parameter(self._create_weights(d_model, self.d_v * num_heads))
        self.query_weights = nn.Parameter(self._create_weights(num_heads * self.d_k, d_model))
        self.key_weights = nn.Parameter(self._create_weights(num_heads * self.d_k, d_model))
        self.value_weights = nn.Parameter(self._create_weights(num_heads * self.d_v, d_model))

    def _create_weights(self, x: int, y: int):
        w = torch.empty(x, y, device=self.device, dtype=self.dtype)
        std = math.sqrt(2 / (x + y))
        nn.init.trunc_normal_(w, mean=0, std=std, a=-3 * std, b=3 * std)
        return w

    def forward(
        self,
        x: Float[Tensor, "... seq_len d_model"],
        token_positions: Float[Tensor, "... seq_len"] | None = None,
    ) -> Float[Tensor, "... seq_len d_model"]:
        Q = einsum(self.query_weights, x, "heads_d_k d_model, ... seq_len d_model -> ... seq_len heads_d_k")
        K = einsum(self.key_weights, x, "heads_d_k d_model, ... seq_len d_model -> ... seq_len heads_d_k")
        V = einsum(self.value_weights, x, "heads_d_v d_model, ... seq_len d_model -> ... seq_len heads_d_v")
        seq_len = x.shape[-2]
        causal_mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device))
        if token_positions is None:
            token_positions = torch.arange(seq_len, device=x.device)
        heads = []
        for i in range(self.num_heads):
            Q_i = Q[..., self.d_k * i : self.d_k * (i + 1)]
            V_i = V[..., self.d_v * i : self.d_v * (i + 1)]
            K_i = K[..., self.d_k * i : self.d_k * (i + 1)]

            if hasattr(self, "rope"):
                Q_i = self.rope(Q_i, token_positions)
                K_i = self.rope(K_i, token_positions)

            heads.append(scaled_dot_product_attention(Q_i, K_i, V_i, causal_mask))

        return einsum(
            self.output_weights, torch.concat(heads, dim=-1), "d_model heads_d_v, ... heads_d_v -> ... d_model"
        )


class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        theta: float | None = None,
        max_seq_len: int | None = None,
        device: Device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()

        self.attn = MultiheadSelfAttention(
            d_model, num_heads, theta=theta, max_seq_len=max_seq_len, device=device, dtype=dtype
        )
        self.ln1 = RMSNorm(d_model, device=device, dtype=dtype)
        self.ffn = PositionWiseFeedForward(d_model, d_ff, device=device, dtype=dtype)
        self.ln2 = RMSNorm(d_model, device=device, dtype=dtype)

    def forward(
        self,
        x: Float[Tensor, "... seq_len d_model"],
        token_positions: Float[Tensor, "... seq_len"] | None = None,
    ) -> Float[Tensor, "... seq_len d_model"]:
        x = x + self.attn(self.ln1(x), token_positions)
        x = x + self.ffn(self.ln2(x))
        return x


class Transformer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        num_layers: int,
        num_heads: int,
        d_model: int,
        d_ff: int,
        theta: float,
        device: Device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()

        self.embeddings = Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d_model, num_heads, d_ff, theta=theta, max_seq_len=context_length, device=device, dtype=dtype
                )
                for _ in range(num_layers)
            ]
        )
        self.norm = RMSNorm(d_model, device=device, dtype=dtype)
        self.proj = Linear(d_model, vocab_size, device=device, dtype=dtype)
        self.context_length = context_length

    def forward(self, token_ids: Tensor) -> Tensor:
        x = self.embeddings(token_ids)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        return self.proj(x)
