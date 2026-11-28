"""xLSTM and Wav2Vec2-based ASR models with CTC heads."""
import logging
from typing import Optional

import torch
import torch.nn as nn
from xlstm import (FeedForwardConfig, mLSTMBlockConfig, mLSTMLayerConfig,
                   sLSTMBlockConfig, sLSTMLayerConfig, xLSTMBlockStack,
                   xLSTMBlockStackConfig)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class Transpose(nn.Module):
    """A helper layer for rearranging axes within nn.Sequential."""
    def __init__(self, dim1: int, dim2: int):
        super().__init__()
        self.dim1, self.dim2 = dim1, dim2

    def forward(self, x):
        return x.transpose(self.dim1, self.dim2)

class ConvFrontend(nn.Module):
    """
    Front end for batch training (Offline Training),
    specially adapted for low-dimensional MFCC (13 channels).
    Keeps the length T constant (without downsampling).
    """
    def __init__(self, hidden_size: int = 768, kernel_size: int = 3, dropout: float = 0.1):
        super().__init__()
        self.in_features = 13

        self.net = nn.Sequential(
            nn.ConstantPad1d((2, 0), 0.0),
            nn.Conv1d(self.in_features, hidden_size // 4, kernel_size=kernel_size, dilation=1),
            Transpose(1, 2), nn.LayerNorm(hidden_size // 4), Transpose(1, 2),
            nn.GELU(),

            nn.ConstantPad1d((4, 0), 0.0),
            nn.Conv1d(hidden_size // 4, hidden_size // 2, kernel_size=kernel_size, dilation=2),
            Transpose(1, 2), nn.LayerNorm(hidden_size // 2), Transpose(1, 2),
            nn.GELU(),

            nn.ConstantPad1d((8, 0), 0.0),
            nn.Conv1d(hidden_size // 2, hidden_size, kernel_size=kernel_size, dilation=4),
            Transpose(1, 2), nn.LayerNorm(hidden_size), Transpose(1, 2),
            nn.GELU(),

            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, T, 13) - a batch with MFCC features
        Returns: (B, T, hidden_size) - pre-computed features for xLSTM_stack
        """
        x = x.permute(0, 2, 1)
        x = self.net(x)
        return x.permute(0, 2, 1)


class ASRxLSTM(nn.Module):
    """xLSTM ASR model: MFCC -> Conv frontend -> xLSTM -> CTC head."""
    def __init__(
        self,
        num_features: int,
        hidden_size: int,
        num_blocks: int,
        num_classes: int,
        num_heads: int = 4,
        context_length: int = 1024,
        dropout: float = 0.1,
        slstm_backend: str = "cuda",
        slstm_at: Optional[list[int]] = None,
        debug: bool = False,
    ) -> None:
        super().__init__()
        self.num_classes  = num_classes
        self.num_features = num_features
        self.hidden_size  = hidden_size
        self.debug        = debug

        assert all(i < num_blocks for i in slstm_at), \
            f"slstm_at={slstm_at} most be less then num_blocks={num_blocks}"

        # Conv frontend
        self.conv_frontend = ConvFrontend(hidden_size, dropout=dropout)

        # xLSTM config and init
        xlstm_cfg = xLSTMBlockStackConfig(
            context_length=context_length,
            num_blocks=num_blocks,
            embedding_dim=hidden_size,
            add_post_blocks_norm=True,
            slstm_at=slstm_at,
            mlstm_block=mLSTMBlockConfig(
                mlstm=mLSTMLayerConfig(
                    conv1d_kernel_size=4,
                    qkv_proj_blocksize=4,
                    num_heads=num_heads,
                )
            ),
            slstm_block=sLSTMBlockConfig(
                slstm=sLSTMLayerConfig(
                    backend=slstm_backend,
                    num_heads=num_heads,
                    conv1d_kernel_size=4,
                    bias_init="powerlaw_blockdependent",
                ),
                feedforward=FeedForwardConfig(
                    proj_factor=1.5,
                    act_fn="gelu",
                ),
            ),
        )
        self.xlstm_stack = xLSTMBlockStack(xlstm_cfg)

        self.ctc_head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, num_classes),
        )

    def get_output_lengths(self, input_lengths: torch.Tensor) -> torch.Tensor:
        """
        Recalculates lengths after all operations that modify T.
        This is necessary for subsampling, in case a stride is needed.
        """
        return input_lengths

    def forward(
        self,
        input_values: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        """
        input_values:   (B, T, 13) - your extracted MFCC features
        attention_mask: (B, T)     - audio padding mask (for HF Trainer)
        labels:         (B, L)     - text token indices (optional)
        """
        # 1. Conv frontend: (B, T, F) -> (B, T, hidden)
        x = self.conv_frontend(input_values)

        # 2. xLSTM
        x = self.xlstm_stack(x)

        # 3. CTC head: (B, T, num_classes) - logits
        logits = self.ctc_head(x)

        if labels is not None:
            return {"logits": logits}
        return logits
