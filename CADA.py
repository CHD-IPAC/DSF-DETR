class TransformerEncoderLayer_CADA(nn.Module):
    """Defines a single layer of the transformer encoder with CADA."""

    def __init__(self, c1, cm=2048, num_heads=8, dropout=0.0, act=nn.GELU(), normalize_before=False):
        """Initialize the TransformerEncoderLayer with CADA module."""
        super().__init__()
        self.cada = ContentAwareDynamicAttention(c1, num_heads=num_heads)
        # Implementation of Feedforward model
        self.fc1 = nn.Conv2d(c1, cm, 1)
        self.fc2 = nn.Conv2d(cm, c1, 1)

        self.norm1 = LayerNorm(c1)
        self.norm2 = LayerNorm(c1)
        self.dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.act = act
        self.normalize_before = normalize_before

    def forward_post(self, src, src_mask=None, src_key_padding_mask=None, pos=None):
        """Performs forward pass with post-normalization."""
        BS, C, H, W = src.size()
        src2 = self.cada(src).permute(0, 2, 1).view([-1, C, H, W]).contiguous()
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        src2 = self.fc2(self.dropout(self.act(self.fc1(src))))
        src = src + self.dropout2(src2)
        return self.norm2(src)

    def forward(self, src, src_mask=None, src_key_padding_mask=None, pos=None):
        """Forward propagates the input through the encoder module."""
        return self.forward_post(src, src_mask, src_key_padding_mask, pos)


class ContentAwareDynamicAttention(nn.Module):
    """Content-Aware Dynamic Attention (CADA) module with dual-branch mechanism."""

    def __init__(self, dim, num_heads, win_size=4, shift_size=2,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm, token_projection='linear', token_mlp='frfn'):
        super().__init__()

        self.dim = dim
        self.num_heads = num_heads
        self.win_size = win_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        self.token_mlp = token_mlp
        assert 0 <= self.shift_size < self.win_size, "shift_size must in 0-win_size"

        self.norm1 = norm_layer(dim)

        # Sparse Self-Attention (SSA) branch - without relative position bias
        self.ssa = WindowAttention_Sparse(
            dim, win_size=to_2tuple(self.win_size), num_heads=num_heads,
            qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop,
            token_projection=token_projection)

        # Dense Self-Attention (DSA) branch - with relative position bias
        self.dsa = WindowAttention_Dense(
            dim, win_size=to_2tuple(self.win_size), num_heads=num_heads,
            qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop,
            token_projection=token_projection)

        # Content-aware gating mechanism (per-window)
        # W_g projects the GAP feature to 2 values (α1, α2)
        self.gate_proj = nn.Linear(dim, 2)

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)

        if token_mlp in ['ffn', 'mlp']:
            self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        elif token_mlp == 'leff':
            self.mlp = LeFF(dim, mlp_hidden_dim, act_layer=act_layer, drop=drop)
        elif token_mlp == 'frfn':
            self.mlp = FRFN(dim, mlp_hidden_dim, act_layer=act_layer, drop=drop)
        else:
            raise Exception("FFN error!")

    def forward(self, x, mask=None):
        B, C, H, W = x.size()
        x_flat = x.flatten(2).permute(0, 2, 1).contiguous()  # B, H*W, C

        # Compute attention mask
        attn_mask = self._compute_attention_mask(x, mask, H, W)

        shortcut = x_flat
        x_norm = self.norm1(x_flat)
        x_view = x_norm.view(B, H, W, C)

        # Cyclic shift
        if self.shift_size > 0:
            shifted_x = torch.roll(x_view, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted_x = x_view

        # Partition windows
        x_windows = window_partition(shifted_x, self.win_size)  # nW*B, win_size, win_size, C
        x_windows = x_windows.view(-1, self.win_size * self.win_size, C)  # nW*B, win_size*win_size, C

        # ============ Content-aware gating (per-window) ============
        # GAP within each window: nW*B, win_size*win_size, C -> nW*B, C
        window_gap = x_windows.mean(dim=1)  # Global Average Pooling within each window

        # Project to gating weights: nW*B, C -> nW*B, 2
        gate_logits = self.gate_proj(window_gap)  # W_g · GAP(X)
        gate_weights = F.softmax(gate_logits, dim=-1)  # [α1, α2] = Softmax(...)

        alpha1 = gate_weights[:, 0].view(-1, 1, 1)  # nW*B, 1, 1
        alpha2 = gate_weights[:, 1].view(-1, 1, 1)  # nW*B, 1, 1

        # ============ Dual-branch attention ============
        # SSA branch: Sparse Self-Attention (Eq. 1)
        y_ssa = self.ssa(x_windows, mask=attn_mask)  # nW*B, win_size*win_size, C

        # DSA branch: Dense Self-Attention (Eq. 2)
        y_dsa = self.dsa(x_windows, mask=attn_mask)  # nW*B, win_size*win_size, C

        # ============ Adaptive fusion (Eq. 3) ============
        # Y = α1·Y_SSA + α2·Y_DSA (per-window fusion)
        y_fused = alpha1 * y_ssa + alpha2 * y_dsa  # nW*B, win_size*win_size, C

        # Merge windows
        y_fused_windows = y_fused.view(-1, self.win_size, self.win_size, C)
        y_fused_shifted = window_reverse(y_fused_windows, self.win_size, H, W)  # B, H, W, C

        # Reverse cyclic shift
        if self.shift_size > 0:
            y_out = torch.roll(y_fused_shifted, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            y_out = y_fused_shifted

        y_out = y_out.view(B, H * W, C)

        x_out = shortcut + self.drop_path(y_out)

        # FFN
        x_out = x_out + self.drop_path(self.mlp(self.norm2(x_out)))

        del attn_mask
        return x_out

    def _compute_attention_mask(self, x, mask, H, W):
        """Compute attention mask combining input mask and shift mask."""
        attn_mask = None

        # Input mask
        if mask is not None:
            input_mask = F.interpolate(mask, size=(H, W)).permute(0, 2, 3, 1)
            input_mask_windows = window_partition(input_mask, self.win_size)
            attn_mask = input_mask_windows.view(-1, self.win_size * self.win_size)
            attn_mask = attn_mask.unsqueeze(2) * attn_mask.unsqueeze(1)
            attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))

        # Shift mask
        if self.shift_size > 0:
            shift_mask = torch.zeros((1, H, W, 1)).type_as(x)
            h_slices = (slice(0, -self.win_size),
                        slice(-self.win_size, -self.shift_size),
                        slice(-self.shift_size, None))
            w_slices = (slice(0, -self.win_size),
                        slice(-self.win_size, -self.shift_size),
                        slice(-self.shift_size, None))
            cnt = 0
            for h in h_slices:
                for w in w_slices:
                    shift_mask[:, h, w, :] = cnt
                    cnt += 1
            shift_mask_windows = window_partition(shift_mask, self.win_size)
            shift_mask_windows = shift_mask_windows.view(-1, self.win_size * self.win_size)
            shift_attn_mask = shift_mask_windows.unsqueeze(1) - shift_mask_windows.unsqueeze(2)
            shift_attn_mask = shift_attn_mask.masked_fill(shift_attn_mask != 0, float(-100.0)).masked_fill(
                shift_attn_mask == 0, float(0.0))
            attn_mask = attn_mask + shift_attn_mask if attn_mask is not None else shift_attn_mask

        return attn_mask


class WindowAttention_Sparse(nn.Module):
    """
    Sparse Self-Attention (SSA) with ReLU^2 activation for sparsity.
    Implements Eq. 1: W_sparse^(i) = ReLU^2(Q_i K^T) / (sum(ReLU^2(Q_i K^T)) + ε)
    """

    def __init__(self, dim, win_size, num_heads, qkv_bias=True, qk_scale=None,
                 attn_drop=0., proj_drop=0., token_projection='linear'):
        super().__init__()
        self.dim = dim
        self.win_size = win_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.epsilon = 1e-8

        # No relative position bias for SSA branch
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, mask=None):
        """
        Args:
            x: input features with shape of (nW*B, N, C)
            mask: (nW, N, N) or None
        """
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # B_, num_heads, N, head_dim

        # Compute Q·K^T (without scaling for ReLU^2)
        attn = (q @ k.transpose(-2, -1))  # B_, num_heads, N, N

        # Apply ReLU^2 for sparsity (Eq. 1)
        attn_relu = torch.relu(attn)
        attn_sparse = attn_relu ** 2  # ReLU^2(Q_i K^T)

        # Row-wise normalization with epsilon
        attn_sum = attn_sparse.sum(dim=-1, keepdim=True) + self.epsilon
        attn_sparse = attn_sparse / attn_sum  # W_sparse

        # Apply mask if provided
        if mask is not None:
            nW = mask.shape[0]
            attn_sparse = attn_sparse.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn_sparse = attn_sparse.view(-1, self.num_heads, N, N)
            # Re-normalize after masking
            attn_sparse = torch.clamp(attn_sparse, min=0)
            attn_sum = attn_sparse.sum(dim=-1, keepdim=True) + self.epsilon
            attn_sparse = attn_sparse / attn_sum

        attn_sparse = self.attn_drop(attn_sparse)

        # Y_SSA = W_sparse · V
        x = (attn_sparse @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class WindowAttention_Dense(nn.Module):
    """
    Dense Self-Attention (DSA) with standard Softmax and relative position bias.
    Implements Eq. 2: Y_DSA = Softmax((Q·K^T)/√d_k + B) · V
    """

    def __init__(self, dim, win_size, num_heads, qkv_bias=True, qk_scale=None,
                 attn_drop=0., proj_drop=0., token_projection='linear'):
        super().__init__()
        self.dim = dim
        self.win_size = win_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5  # 1/√d_k

        # Relative position bias (B in Eq. 2)
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * win_size[0] - 1) * (2 * win_size[1] - 1), num_heads))

        # Get pair-wise relative position index
        coords_h = torch.arange(self.win_size[0])
        coords_w = torch.arange(self.win_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w]))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += self.win_size[0] - 1
        relative_coords[:, :, 1] += self.win_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.win_size[1] - 1
        relative_position_index = relative_coords.sum(-1)
        self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        nn.init.trunc_normal_(self.relative_position_bias_table, std=.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, mask=None):
        """
        Args:
            x: input features with shape of (nW*B, N, C)
            mask: (nW, N, N) or None
        """
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # (Q·K^T)/√d_k
        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))

        # Add relative position bias B (Eq. 2)
        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.win_size[0] * self.win_size[1], self.win_size[0] * self.win_size[1], -1)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)

        # Apply mask if provided
        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)

        attn = self.attn_drop(attn)

        # Y_DSA = Softmax(...) · V
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x
