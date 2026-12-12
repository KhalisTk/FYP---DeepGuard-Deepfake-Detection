"""
model.py — ResNet-18 + bidirectional LSTM + attention
=======================================================
  clip (B,T,3,224,224) -> ResNet-18 per frame (ImageNet weights, final layer removed) -> (B,T,512)
                       -> Bi-LSTM (256 each way)                                     -> (B,T,512)
                       -> attention over the T frames (which frames matter)          -> (B,512)
                       -> dropout + linear                                           -> logit -> P(fake)
Kept free of any project settings so the deploy bundle can import it on its own.
"""
import torch
import torch.nn as nn
import torchvision


class ResNetLSTM(nn.Module):
    def __init__(self, hidden=256, layers=1, bidirectional=True, dropout=0.4, pretrained=True):
        super().__init__()
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = torchvision.models.resnet18(weights=weights)
        backbone.fc = nn.Identity()
        self.backbone, self.feat_dim = backbone, 512
        self.lstm = nn.LSTM(self.feat_dim, hidden, num_layers=layers, batch_first=True,
                            bidirectional=bidirectional, dropout=dropout if layers > 1 else 0.0)
        d = hidden * (2 if bidirectional else 1)
        self.attn = nn.Sequential(nn.Linear(d, 128), nn.Tanh(), nn.Linear(128, 1))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, 1))
        self.args = dict(hidden=hidden, layers=layers, bidirectional=bidirectional, dropout=dropout)

    def set_backbone_trainable(self, flag: bool):
        for p in self.backbone.parameters():
            p.requires_grad = flag

    def forward(self, x, return_attn=False):
        B, T, C, H, W = x.shape
        f = self.backbone(x.reshape(B * T, C, H, W)).reshape(B, T, self.feat_dim)
        seq, _ = self.lstm(f)
        a = torch.softmax(self.attn(seq).squeeze(-1), dim=1)
        logit = self.head((seq * a.unsqueeze(-1)).sum(1)).squeeze(-1)
        return (logit, a) if return_attn else logit


def build_model(pretrained=True, device="cpu", **kw):
    m = ResNetLSTM(pretrained=pretrained, **kw).to(device)
    return m


def trajectory_features(x, eps=1e-4):
    """Perceptual-straightening features of an embedding sequence (after ReStraV, NeurIPS 2025).
    x: (B, T, D) per-frame embeddings. The video is a path through embedding space:
      step size s_t  = |e_{t+1} - e_t|                    (T-1)  how far the look moves per frame
      curvature c_t  = angle between step t and step t+1   (T-2)  how sharply the path bends (radians)
    Real videos tend to trace straighter paths than generated ones. Steps shorter than eps (repeated frames)
    are left out of the curvature. Returns (B, 2T-3 + 8): 4 x s_t, c_t, then mean/std/min/max of each."""
    d = x[:, 1:] - x[:, :-1]
    s = d.norm(dim=-1)                                                       # (B, T-1)
    cos = (d[:, 1:] * d[:, :-1]).sum(-1) / (s[:, 1:] * s[:, :-1]).clamp(min=eps * eps)
    c = torch.acos(cos.clamp(-1 + 1e-6, 1 - 1e-6))                          # (B, T-2)
    ok = ((s[:, 1:] > eps) & (s[:, :-1] > eps)).float()
    c = c * ok
    n = ok.sum(1).clamp(min=1)
    c_mean = c.sum(1) / n
    c_std = (((c - c_mean[:, None]) ** 2) * ok).sum(1).div(n).sqrt()
    c_max = c.max(1).values
    c_min = torch.where(ok > 0, c, torch.full_like(c, 3.1416)).min(1).values * (ok.sum(1) > 0).float()
    stats = torch.stack([s.mean(1), s.std(1), s.min(1).values, s.max(1).values, c_mean, c_std, c_min, c_max], 1)
    return torch.cat([4 * s, c, stats * torch.tensor([4, 4, 4, 4, 1, 1, 1, 1.0], device=x.device)], 1)


class AppearanceNet(nn.Module):
    """v3 APPEARANCE branch: 16 frozen CLIP embeddings (+ their frame-to-frame differences) -> Bi-LSTM ->
    attention, joined with the path's TRAJECTORY features (step size + curvature, trajectory_features) -> logit.
    Small: trains in minutes on cached embeddings. The trajectory part is computed inside the model from the same
    embeddings, so data, cache and bot need nothing extra."""

    def __init__(self, in_dim=512, hidden=128, dropout=0.3, traj=False, frames=16):
        super().__init__()
        self.norm = nn.LayerNorm(2 * in_dim)
        self.proj = nn.Sequential(nn.Linear(2 * in_dim, 256), nn.GELU(), nn.Dropout(dropout))
        self.lstm = nn.LSTM(256, hidden, batch_first=True, bidirectional=True)
        self.attn = nn.Sequential(nn.Linear(2 * hidden, 64), nn.Tanh(), nn.Linear(64, 1))
        self.traj = bool(traj)
        t_dim = 0
        if self.traj:
            t_dim = 32
            self.traj_mlp = nn.Sequential(nn.Linear(2 * frames - 3 + 8, 64), nn.GELU(), nn.Dropout(dropout),
                                          nn.Linear(64, t_dim), nn.GELU())
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden + t_dim, 1))
        self.args = dict(in_dim=in_dim, hidden=hidden, dropout=dropout, traj=self.traj, frames=frames)

    def forward(self, x, return_attn=False):                 # x: (B, T, D)
        d = torch.cat([torch.zeros_like(x[:, :1]), x[:, 1:] - x[:, :-1]], dim=1)
        h = self.proj(self.norm(torch.cat([x, d], dim=-1)))
        seq, _ = self.lstm(h)
        a = torch.softmax(self.attn(seq).squeeze(-1), dim=1)
        z = (seq * a.unsqueeze(-1)).sum(1)
        if self.traj:
            f = self.args["frames"]
            xt = x[:, :f] if x.shape[1] >= f else torch.cat([x, x[:, -1:].expand(-1, f - x.shape[1], -1)], 1)
            z = torch.cat([z, self.traj_mlp(trajectory_features(xt.float()))], 1)
        logit = self.head(z).squeeze(-1)
        return (logit, a) if return_attn else logit
