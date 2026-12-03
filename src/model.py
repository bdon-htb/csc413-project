import torch
import torch.nn as nn


class TransformerBlock(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        feedforward_dim: int,
        dropout: float = 0.1
    ):
        super().__init__()

        self.attention = nn.MultiheadAttention(
            embed_dim=embedding_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.feedforward = nn.Sequential(
            nn.Linear(embedding_dim, feedforward_dim),
            nn.GELU(),
            nn.Linear(feedforward_dim, embedding_dim)
        )

        self.norm1 = nn.LayerNorm(embedding_dim)
        self.norm2 = nn.LayerNorm(embedding_dim)

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        causal_mask: torch.Tensor,
    ) -> torch.Tensor:
        
        # Multi-head self attention.
        attention_output, _ = self.attention(
            query=x,
            key=x,
            value=x,
            attn_mask=causal_mask,
            need_weights=False,
        )

        # Residual connection and normalization.
        x = self.norm1(x + self.dropout(attention_output))

        # Feed-forward netwrk.
        feedforward_output = self.feedforward(x)

        # Residual connection and normalization.
        x = self.norm2(x + self.dropout(feedforward_output))

        return x


class DungeonTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        max_sequence_length: int,
        embedding_dim: int = 256,
        num_heads: int = 4,
        num_layers: int = 4,
        feedforward_dim: int = 1024,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.max_sequence_length = max_sequence_length

        self.token_embedding = nn.Embedding(
            vocab_size, embedding_dim
        )

        self.position_embedding = nn.Embedding(
            max_sequence_length, embedding_dim
        )

        self.blocks = nn.ModuleList([
            TransformerBlock(
                embedding_dim=embedding_dim,
                num_heads=num_heads,
                feedforward_dim=feedforward_dim,
                dropout=dropout,
            )
            for _ in range(num_layers)
        ])

        self.dropout = nn.Dropout(dropout)

        self.output = nn.Linear(embedding_dim, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length = x.shape

        if sequence_length > self.max_sequence_length:
            raise ValueError("Maximum sequence length exceeded.")

        positions = torch.arange(
            sequence_length,
            device=x.device,
        )

        # Combine token and positional embeddings.
        x = self.token_embedding(x) + self.position_embedding(positions)
        x = self.dropout(x)

        # Construct causal attention mask.
        causal_mask = torch.triu(
            torch.ones(
                sequence_length,
                sequence_length,
                dtype=torch.bool,
                device=x.device,
            ),
            diagonal=1,
        )

        # Pass through each Transformer block.
        for block in self.blocks:
            x = block(x, causal_mask)

        # Project embeddings into vocabulary logits.
        return self.output(x)


if __name__ == "__main__":
    from cfg import MAX_SEQUENCE_LENGTH

    vocab_size = 97

    model = DungeonTransformer(
        vocab_size=vocab_size,
        max_sequence_length=MAX_SEQUENCE_LENGTH,
    )

    x = torch.randint(
        0, vocab_size, (8, 276)
    )

    logits = model(x)

    print("Input shape:", x.shape)
    print("Output shape:", logits.shape)

    parameter_count = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print(f"Trainable parameters: {parameter_count:,}")

    assert logits.shape == (8, 276, vocab_size)
    assert torch.isfinite(logits).all()

    print("DungeonTransformer test passed.")