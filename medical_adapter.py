import torch
import torch.nn as nn
import torch.nn.functional as F
import os


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)

        x_cat = torch.cat([avg_out, max_out], dim=1)

        x_out = self.conv1(x_cat)
        return self.sigmoid(x_out)


class MedicalDetailAdapter(nn.Module):

    def __init__(self, in_chans=3, embed_dim=1152, dropout=0.3):
        super().__init__()

        self.last_attn_map = None

        self.stem = nn.Sequential(
            # Stage 1
            nn.Conv2d(in_chans, embed_dim // 4, kernel_size=4, stride=4),
            nn.GroupNorm(num_groups=32, num_channels=embed_dim // 4),
            nn.GELU(),
            # Stage 2
            nn.Conv2d(embed_dim // 4, embed_dim // 2, kernel_size=2, stride=2),
            nn.GroupNorm(num_groups=32, num_channels=embed_dim // 2),
            nn.GELU(),
            # Stage 3
            nn.Conv2d(embed_dim // 2, embed_dim, kernel_size=2, stride=2),
            nn.GroupNorm(num_groups=32, num_channels=embed_dim),
        )

        self.sa = SpatialAttention(kernel_size=7)

        self.align_proj = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim)
        )

        self.gate = nn.Parameter(torch.ones(embed_dim) * 0.0001)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)

    def forward(self, x, target_grid_size=None):
        features = self.stem(x)

        attention_map = self.sa(features)
        attended_features = features * (1 + attention_map)

        if target_grid_size is not None:
            attended_features = F.interpolate(
                attended_features,
                size=target_grid_size,
                mode='bilinear',
                align_corners=False
            )
            attention_map = F.interpolate(
                attention_map,
                size=target_grid_size,
                mode='bilinear',
                align_corners=False
            )

        flat_features = attended_features.flatten(2).transpose(1, 2)

        aligned_features = self.align_proj(flat_features)

        return aligned_features * self.gate, attention_map


def attach_medical_adapter(model, adapter):

    vision_model = model.model.vision_model
    original_forward = vision_model.forward

    try:
        base_dtype = next(vision_model.parameters()).dtype
    except StopIteration:
        base_dtype = torch.float32

    adapter.to(dtype=base_dtype, device=model.device)

    model.medical_adapter = adapter

    def new_vision_forward(pixel_values, **kwargs):
        pixel_values = pixel_values.to(dtype=base_dtype)

        vision_outputs = original_forward(pixel_values, **kwargs)
        base_features = vision_outputs.last_hidden_state

        seq_len = base_features.shape[1]

        grid_h = int(seq_len ** 0.5)
        num_special_tokens = seq_len - (grid_h * grid_h)
        target_grid_size = (grid_h, grid_h)

        detail_features, attn_map = adapter(pixel_values, target_grid_size=target_grid_size)
        model.medical_adapter.last_attn_map = attn_map

        if num_special_tokens > 0:
            vision_outputs.last_hidden_state = vision_outputs.last_hidden_state.clone()
            vision_outputs.last_hidden_state[:, num_special_tokens:, :] = \
                base_features[:, num_special_tokens:, :] + detail_features
        else:
            vision_outputs.last_hidden_state = base_features + detail_features

        return vision_outputs

    vision_model.forward = new_vision_forward

    print(f"MedicalAdapter 已挂载 (Mean Gate: {adapter.gate.mean().item():.6f})")
    return model


def save_adapter_weight(model, save_path, iter_num, is_best=False):

    if hasattr(model, 'medical_adapter'):
        adapter_dir = os.path.join(save_path, 'medical_adapter')
        os.makedirs(adapter_dir, exist_ok=True)
        name = 'best.pth' if is_best else f'adapter_{iter_num}.pth'
        torch.save(model.medical_adapter.state_dict(), os.path.join(adapter_dir, name))
        print(f"Medical Adapter saved to: {os.path.join(adapter_dir, name)}")
