"""Flow-matching UNet with a transformer encoder over ERA5 pressure levels.

Port of ``FlowTransformerCompressUNet`` (and the parts of its parent
``FlowAttCompressUNet`` it uses) from the corrdiff research code base. Only the
configuration of the released cloudflow model is supported:

* attention ``att_version=2`` (every head attends over all pressure levels),
* ``version2=True`` (variable-major ERA5 channel layout; surface variables
  bypass the compression and reach the UNet directly),
* the compact attention path, in which the ERA5 encoder runs once per unique
  ERA5 cell and is scattered back to the MODIS grid.

Parameter and buffer names are unchanged from corrdiff so that its ``.mdlus``
checkpoints load directly.
"""

import math

import torch
from physicsnemo.models.diffusion import Conv2d, Linear, UNet, weight_init
from physicsnemo.models.diffusion.song_unet import SongUNet
from physicsnemo.models.diffusion.unet import MetaData
from physicsnemo.registry import ModelRegistry
from torch import nn

OUTPUT_TRANSFORMS = ("none", "sigmoid")


def _get_channel_shapes(input_channels: list) -> tuple[int, int, torch.Tensor]:
    """Number of atmospheric (pressure-level) variables, number of surface
    variables and the sorted pressure levels of the input channel metadata.

    Each entry of ``input_channels`` is a dict with ``name`` and ``level``;
    pressure-level channels are named ``{var}_{level}``, surface channels have
    an empty ``level``.
    """
    pressure_levels = sorted(set(int(ch["level"]) for ch in input_channels if len(ch["level"]) > 0))
    num_atmos_vars = len(
        set(ch["name"][: -len("_" + ch["level"])] for ch in input_channels if len(ch["level"]) > 0)
    )
    num_surf_vars = len(set(ch["name"] for ch in input_channels if ch["level"] == ""))
    return num_atmos_vars, num_surf_vars, torch.Tensor(pressure_levels)


def _output_sigmoid_mask(
    output_transforms: list[str] | None, img_out_channels: int
) -> torch.Tensor:
    """(img_out_channels,) bool mask of the output channels passed through a
    sigmoid, so that their x-prediction lies in (0, 1). ``None`` leaves all
    channels untransformed."""
    if output_transforms is None:
        return torch.zeros(img_out_channels, dtype=torch.bool)
    if len(output_transforms) != img_out_channels:
        raise ValueError(
            f"output_transforms has {len(output_transforms)} entries, "
            f"expected one per output channel ({img_out_channels})"
        )
    invalid = [t for t in output_transforms if t not in OUTPUT_TRANSFORMS]
    if invalid:
        raise ValueError(
            f"output_transforms entries must be one of {OUTPUT_TRANSFORMS}, got {invalid}"
        )
    return torch.tensor([t == "sigmoid" for t in output_transforms])


def _apply_output_transforms(
    D_x: torch.Tensor, sigmoid_mask: torch.Tensor, has_sigmoid: bool
) -> torch.Tensor:
    """Sigmoid on the masked image channels of the fp32 output ``D_x``.

    Channels after the image outputs (discrete NaN-flow logits) are left
    unchanged. ``has_sigmoid`` is a Python bool so that the branch is static
    under ``torch.compile``.
    """
    if not has_sigmoid:
        return D_x
    n = sigmoid_mask.shape[0]
    img = torch.where(sigmoid_mask.view(1, -1, 1, 1), torch.sigmoid(D_x[:, :n]), D_x[:, :n])
    return torch.cat((img, D_x[:, n:]), dim=1)


class FourierLevelEmbedding(nn.Module):
    """Fourier embeddings of pressure levels.

    Modelled on the Aurora vertical pressure-level encodings:
    https://github.com/microsoft/aurora/blob/4ccd1fa0cdb6d7e4909eefbba0e3c1aefca3b5a5/aurora/model/fourier.py#L21
    """

    def __init__(self, lower: float, upper: float, d: int):
        super().__init__()
        if d % 2 != 0:
            raise ValueError("The dimensionality must be a multiple of two.")
        self.register_buffer(
            "wavelengths",
            torch.logspace(math.log10(lower), math.log10(upper), d // 2, base=10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        wavelengths = self.wavelengths.to(x.dtype)
        x = x.ger(2 * torch.pi / wavelengths)
        return torch.cat([x.cos(), x.sin()], dim=-1)


class MultiHeadAttention(nn.Module):
    """Cross-attention pooling of the per-level tokens with learned queries.

    Every head attends over all pressure levels (corrdiff ``att_version=2``).
    The outputs of all heads and queries are concatenated and projected to
    ``out_channels`` with a 1x1 convolution.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        latent_dim: int = 32,
        num_heads: int = 8,
        num_queries: int = 1,
        amp_mode: bool = False,
        fused_conv_bias: bool = False,
    ):
        super().__init__()
        self.q = nn.Parameter(
            weight_init(
                (num_heads, num_queries, latent_dim),
                mode="xavier_uniform",
                fan_in=num_heads * latent_dim,
                fan_out=num_heads * num_queries,
            )
        )
        self.kv = Conv2d(
            in_channels=in_channels,
            out_channels=2 * latent_dim * num_heads,
            kernel=1,
            fused_conv_bias=fused_conv_bias,
            amp_mode=amp_mode,
        )
        self.proj = Conv2d(
            in_channels=num_heads * num_queries * latent_dim,
            out_channels=out_channels,
            kernel=1,
            fused_conv_bias=fused_conv_bias,
            amp_mode=amp_mode,
        )
        self.num_heads = num_heads
        self.latent_dim = latent_dim
        self.amp_mode = amp_mode

        # Attention weights / pre-projection output of the last forward pass,
        # stored only when capture_attn_weights is set (z_atmos capture).
        self.capture_attn_weights = False
        self._attn_weights_cache = None
        self._attn_out_cache = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x``: (B, L, Z, H, W) level tokens -> (B, out_channels, H, W)."""
        q = self.q.to(x.dtype)

        B, L = x.shape[0], x.shape[1]
        H, W = x.shape[-2], x.shape[-1]
        kv = self.kv(x.flatten(0, 1)).reshape(B, L, -1, H, W)  # (B, L, 2*d*h, H, W)
        # Conv channels laid out as (h, d, 2): every head gets a key/value for
        # every level.
        k, v = (
            kv.reshape(B, L, self.num_heads, self.latent_dim, 2, H, W)
            .permute(0, 5, 6, 2, 1, 3, 4)  # (B, H, W, h, L, d, 2)
            .reshape(B * H * W, self.num_heads, L, self.latent_dim, 2)
            .unbind(-1)
        )

        if self.capture_attn_weights:
            # scaled_dot_product_attention does not return the weights.
            scores = torch.einsum("hqd,bhld->bhql", q, k) / math.sqrt(self.latent_dim)
            self._attn_weights_cache = torch.softmax(scores, dim=-1).detach()

        attn = nn.functional.scaled_dot_product_attention(
            q, k, v, scale=1 / math.sqrt(self.latent_dim)
        )  # (B*H*W, h, q, d)
        out = torch.permute(attn.reshape(B, H, W, -1), (0, 3, 1, 2))  # (B, h*q*d, H, W)
        if self.capture_attn_weights:
            self._attn_out_cache = out.detach()
        return self.proj(out)


class FlowTransformerCompressUNet(UNet):
    """Flow-matching x-prediction UNet conditioned on compressed ERA5 profiles.

    For every unique ERA5 cell of a tile, each pressure level of the atmospheric
    profile is embedded (1x1 conv over the variables plus a Fourier pressure
    embedding), the level tokens pass through a transformer encoder, and
    ``att_queries`` learned queries pool them into ``compressed_input_channels``
    features (``z_atmos``). These are scattered back to the MODIS grid and
    concatenated with the surface channels (e.g. SST, AOD), the noisy state
    and, with the discrete NaN flow, the one-hot NaN states, before a SongUNet
    predicts the clean image (plus the NaN-flow logits).

    The per-cell computation needs two index tensors computed outside the model
    (see :func:`cloudflow.compact.compute_compact_indices`; ``torch.unique`` is
    not ``torch.compile`` compatible):

    * ``compact_representative`` (B, P): one pixel index per unique ERA5 cell,
    * ``compact_inverse`` (B, H*W): the compact index of every pixel.

    Parameters
    ----------
    img_resolution
        Training patch size (H, W).
    img_in_channels
        Number of conditioning channels (ERA5 levels x variables + surface).
    model_channels
        Base channel count of the SongUNet.
    img_out_channels
        Number of continuous output channels (MODIS bands + L2 channels).
    input_channels
        Per-channel metadata dicts (``name``, ``level``) of the conditioning.
    compressed_input_channels
        Channels of the pooled ERA5 representation ``z_atmos``.
    att_latent_dim, att_heads, att_queries
        Token width, number of heads and number of pooling queries.
    num_encoder_layers, encoder_dropout
        Depth and dropout of the transformer encoder over levels.
    nan_flow_in_channels, nan_flow_out_channels
        Extra input (one-hot NaN states) and output (NaN logits) channels of
        the discrete NaN flow; 0 disables it.
    output_transforms
        Per output channel ``"none"`` or ``"sigmoid"``.
    att_version, version2
        Kept for checkpoint compatibility; only ``2`` / ``True`` are supported.
    **model_kwargs
        Forwarded to the SongUNet (e.g. ``channel_mult``, ``attn_resolutions``,
        ``checkpoint_level``, ``amp_mode``).
    """

    def __init__(
        self,
        img_resolution: int | tuple[int, int],
        img_in_channels: int,
        model_channels: int,
        img_out_channels: int,
        input_channels: list,
        use_fp16: bool = False,
        compressed_input_channels: int = 64,
        att_latent_dim: int = 32,
        att_heads: int = 8,
        att_queries: int = 1,
        num_encoder_layers: int = 6,
        encoder_dropout: float = 0.1,
        nan_flow_in_channels: int = 0,
        nan_flow_out_channels: int = 0,
        output_transforms: list[str] | None = None,
        att_version: int = 2,
        version2: bool = True,
        **model_kwargs: dict,
    ):
        if att_version != 2 or not version2:
            raise ValueError(
                f"Only att_version=2 and version2=True are supported, got "
                f"att_version={att_version}, version2={version2}."
            )
        super(UNet, self).__init__(meta=MetaData)

        if isinstance(img_resolution, int):
            self.img_shape_x = self.img_shape_y = img_resolution
        else:
            self.img_shape_y = img_resolution[0]
            self.img_shape_x = img_resolution[1]

        self.img_in_channels = img_in_channels
        self.img_out_channels = img_out_channels
        self.nan_flow_in_channels = nan_flow_in_channels
        self.nan_flow_out_channels = nan_flow_out_channels
        # Not persistent: rebuilt from the constructor args stored in the
        # checkpoint.
        self.register_buffer(
            "output_sigmoid_mask",
            _output_sigmoid_mask(output_transforms, img_out_channels),
            persistent=False,
        )
        self.has_output_sigmoid = bool(self.output_sigmoid_mask.any())

        self.num_atmos_vars, self.num_surf_vars, self.press_levels = _get_channel_shapes(
            input_channels
        )
        self.total_num_levels = len(self.press_levels)

        N_grid_channels = model_kwargs.get("N_grid_channels", 0)
        unet_in_channels = (
            img_out_channels
            + compressed_input_channels
            + N_grid_channels
            + self.num_surf_vars
            + nan_flow_in_channels
        )
        self.model = SongUNet(
            img_resolution=img_resolution,
            in_channels=unet_in_channels,
            out_channels=img_out_channels + nan_flow_out_channels,
            model_channels=model_channels,
            **model_kwargs,
        )
        self.use_fp16 = use_fp16

        # self.amp_mode is a property forwarding to self.model, so these
        # layers must be built after the SongUNet.
        self.atmos_embed = Conv2d(
            in_channels=self.num_atmos_vars,
            out_channels=att_latent_dim,
            kernel=1,
            fused_conv_bias=True,
            amp_mode=self.amp_mode,
            init_mode="xavier_uniform",
        )
        self.multi_head_attention = MultiHeadAttention(
            in_channels=att_latent_dim,
            out_channels=compressed_input_channels,
            latent_dim=att_latent_dim,
            num_heads=att_heads,
            num_queries=att_queries,
            amp_mode=self.amp_mode,
        )
        self.press_level_encoding = FourierLevelEmbedding(
            lower=self.press_levels[0], upper=self.press_levels[-1], d=att_latent_dim
        )
        self.press_level_embed = Linear(att_latent_dim, att_latent_dim, amp_mode=self.amp_mode)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=att_latent_dim,
            nhead=att_heads,
            dim_feedforward=4 * att_latent_dim,
            dropout=encoder_dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)

        # z_atmos capture (generation-time analysis): when set, the last
        # forward pass stores the pooled ERA5 latents and attention weights.
        self.capture_z_atmos = False
        self._z_atmos_cache = None
        self._z_compact_cache = None
        self._attn_weights_cache = None
        self._attn_out_cache = None

    def forward(
        self,
        x: torch.Tensor,
        img_lr: torch.Tensor,
        sigma: torch.Tensor,
        force_fp32: bool = False,
        compact_representative: torch.Tensor | None = None,
        compact_inverse: torch.Tensor | None = None,
        z_atmos_override: torch.Tensor | None = None,
        **model_kwargs: dict,
    ) -> torch.Tensor:
        """Predict the clean image (and NaN-flow logits).

        Parameters
        ----------
        x
            Noisy state (B, img_out_channels [+ nan_flow_in_channels], H, W).
        img_lr
            Normalized conditioning (B, img_in_channels, H, W): the
            variable-major ERA5 pressure-level block followed by the surface
            channels.
        sigma
            Flow time t of shape (B, 1, 1, 1) or (B,).
        compact_representative, compact_inverse
            Compact ERA5 indices; required unless ``z_atmos_override`` is given.
        z_atmos_override
            Optional (B, compressed_input_channels, H, W) latents used instead
            of the ERA5 encoder output (e.g. latents reconstructed from cloud
            controlling factors). The encoder is skipped.

        Returns
        -------
        torch.Tensor
            (B, img_out_channels + nan_flow_out_channels, H, W), float32.
        """
        dtype = (
            torch.float16
            if (self.use_fp16 and not force_fp32 and x.device.type == "cuda")
            else torch.float32
        )

        num_levels = self.total_num_levels
        B, _, H, W = img_lr.shape
        img_lr = img_lr.to(dtype)

        # Surface channels follow the full pressure-level block.
        img_surf = img_lr[:, self.num_atmos_vars * num_levels :]
        img_atmos = img_lr[:, : self.num_atmos_vars * num_levels]

        self.multi_head_attention.capture_attn_weights = self.capture_z_atmos

        if z_atmos_override is not None:
            expected = (B, self.multi_head_attention.proj.out_channels, H, W)
            if tuple(z_atmos_override.shape) != expected:
                raise ValueError(
                    f"z_atmos_override has shape {tuple(z_atmos_override.shape)}, "
                    f"expected {expected}"
                )
            z_atmos = z_atmos_override.to(dtype)
            if self.capture_z_atmos:
                # No encoder ran: no attention data; the compact latents are
                # the override at the representative pixel of each cell.
                self._attn_weights_cache = None
                self._attn_out_cache = None
                self._z_compact_cache = None
                if compact_representative is not None:
                    C_z = z_atmos.shape[1]
                    gather_idx = compact_representative.unsqueeze(1).expand(
                        B, C_z, compact_representative.shape[1]
                    )
                    self._z_compact_cache = torch.gather(
                        z_atmos.reshape(B, C_z, H * W), 2, gather_idx
                    ).detach()
        else:
            if compact_representative is None or compact_inverse is None:
                raise ValueError(
                    "compact_representative and compact_inverse are required "
                    "(see cloudflow.compact.compute_compact_indices)."
                )
            pressure_levels = self.press_levels.to(dtype=dtype, device=x.device)
            press_embed = self.press_level_embed(self.press_level_encoding(pressure_levels))
            z_atmos = self._compact_attention(
                img_atmos, compact_representative, compact_inverse, press_embed, B, H, W
            )

        if self.capture_z_atmos:
            self._z_atmos_cache = z_atmos.detach()

        img_lr = torch.cat((z_atmos, img_surf), dim=1)
        x = torch.cat((x.to(dtype), img_lr), dim=1)
        F_x = self.model(x.to(dtype), sigma.to(dtype).flatten(), class_labels=None, **model_kwargs)

        if (F_x.dtype != dtype) and not torch.is_autocast_enabled():
            raise ValueError(f"Expected the dtype to be {dtype}, but got {F_x.dtype} instead.")

        return _apply_output_transforms(
            F_x.to(torch.float32), self.output_sigmoid_mask, self.has_output_sigmoid
        )

    def _compact_attention(
        self,
        img_atmos: torch.Tensor,
        compact_representative: torch.Tensor,
        compact_inverse: torch.Tensor,
        press_embed: torch.Tensor,
        B: int,
        H: int,
        W: int,
    ) -> torch.Tensor:
        """Encode the unique ERA5 cells only, then expand to the pixel grid.

        Returns ``z_atmos`` of shape (B, compressed_input_channels, H, W).
        """
        num_levels = self.total_num_levels
        max_unique = compact_representative.shape[1]
        C = img_atmos.shape[1]

        # (B, C, P): the profiles of the representative pixels.
        gather_idx = compact_representative.unsqueeze(1).expand(B, C, max_unique)
        compact_atmos = torch.gather(img_atmos.reshape(B, C, H * W), 2, gather_idx)

        # Variable-major channels: (B, V, L, P) -> (B, L, V, P).
        compact_atmos = (
            compact_atmos.reshape(B, self.num_atmos_vars, num_levels, max_unique)
            .permute(0, 2, 1, 3)
            .contiguous()
        )
        # (B*L, V, P, 1) -> (B, L, Z, P) via the 1x1 conv.
        compact_embed = self.atmos_embed(compact_atmos.flatten(0, 1).unsqueeze(-1)).reshape(
            B, num_levels, -1, max_unique
        )
        compact_embed = compact_embed + press_embed[None, :, :, None]
        compact_embed = self._encode_levels(compact_embed)

        # Pooling with a dummy spatial dim: (B, L, Z, P, 1) -> (B, out, P).
        z_compact = self.multi_head_attention(compact_embed.unsqueeze(-1)).squeeze(-1)

        if self.capture_z_atmos:
            self._z_compact_cache = z_compact.detach()
            # (B*P, h, q, L) -> (B, h, q, L, P)
            h = self.multi_head_attention.num_heads
            raw_w = self.multi_head_attention._attn_weights_cache
            num_queries = raw_w.shape[2]
            self._attn_weights_cache = raw_w.reshape(
                B, max_unique, h, num_queries, num_levels
            ).permute(0, 2, 3, 4, 1)
            self._attn_out_cache = self.multi_head_attention._attn_out_cache.squeeze(-1)

        out_channels = z_compact.shape[1]
        expand_idx = compact_inverse.unsqueeze(1).expand(B, out_channels, H * W)
        return torch.gather(z_compact, 2, expand_idx).reshape(B, out_channels, H, W)

    def _encode_levels(self, embed: torch.Tensor) -> torch.Tensor:
        """Transformer encoder over the level tokens of every ERA5 cell.

        ``embed``: (B, L, Z, P) -> (B, L, Z, P); each of the P cells is a
        sequence of L tokens of width Z = att_latent_dim.
        """
        B, L, Z, P = embed.shape
        tokens = embed.permute(0, 3, 1, 2).reshape(B * P, L, Z)
        tokens = self.encoder(tokens, src_key_padding_mask=None)
        return tokens.reshape(B, P, L, Z).permute(0, 2, 3, 1)


def _register() -> None:
    """Register the model class with physicsnemo's model registry.

    Checkpoints trained in corrdiff record the class under its original module
    path (``models.unet_preprocess``), which does not exist here. Registering
    the class by name lets ``Module.from_checkpoint`` resolve it from the
    registry instead of importing that module.
    """
    registry = ModelRegistry()
    if "FlowTransformerCompressUNet" not in registry.list_models():
        registry.register(FlowTransformerCompressUNet, name="FlowTransformerCompressUNet")


_register()
