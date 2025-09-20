# model.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class Paderborn1DNet(nn.Module):
    """
    Conv1d(k=17, out=128)->BN->ReLU->MaxPool(16)
    Conv1d(k=17, out=128)->BN->ReLU->MaxPool(16)
    Conv1d(k=3,  out=128)->BN->ReLU->MaxPool(2)
    -> Flatten -> FC -> BN -> ReLU -> Dropout -> FC(num_classes)
    """
    def __init__(self, in_channels=1, input_length=2800, num_classes=3, fc_hidden=256, dropout_p=0.5):
        super().__init__()
        def conv_block(in_ch, out_ch, k):
            pad = k // 2
            return nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=k, stride=1, padding=pad),
                nn.BatchNorm1d(out_ch),
                nn.ReLU(inplace=True)
            )
        self.conv1 = conv_block(in_channels, 128, 17)
        self.pool1 = nn.MaxPool1d(16)
        self.conv2 = conv_block(128, 128, 17)
        self.pool2 = nn.MaxPool1d(16)
        self.conv3 = conv_block(128, 128, 3)
        self.pool3 = nn.MaxPool1d(2)

        down = 16 * 16 * 2
        final_time = max(1, input_length // down)
        flat_dim = 128 * final_time

        self.fc1 = nn.Linear(flat_dim, fc_hidden)
        self.bn_fc1 = nn.BatchNorm1d(fc_hidden)
        self.dropout = nn.Dropout(dropout_p)
        self.fc2 = nn.Linear(fc_hidden, num_classes)

        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x); x = self.pool1(x)
        x = self.conv2(x); x = self.pool2(x)
        x = self.conv3(x); x = self.pool3(x)
        x = x.view(x.size(0), -1)
        x = self.fc1(x); x = self.bn_fc1(x); x = F.relu(x, inplace=True)
        x = self.dropout(x)
        logits = self.fc2(x)
        return logits


class GatingNet1D(nn.Module):
    """
    门控网络：输入(B,C,L) -> 轻量Conv -> GAP -> FC(2) -> softmax, 输出(B,2)
    """
    def __init__(self, in_channels=1):
        super().__init__()
        self.feat = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=7, padding=3, bias=False),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(4),
            nn.Conv1d(32, 64, kernel_size=5, padding=2, bias=False),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(4),
            nn.AdaptiveAvgPool1d(1)  # -> (B,64,1)
        )
        self.fc = nn.Linear(64, 2)

        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.feat(x).squeeze(-1)   # (B,64)
        scores = self.fc(z)            # (B,2)
        w = F.softmax(scores, dim=1)   # (B,2), w1+w2=1
        return w


class ClientTwoNets(nn.Module):
    """
    客户端组合模型：shared_net + personalized_net + gating
    forward(x1, x2=None) -> fused logits
    - shared_net: 会在每轮开始被服务器的 global_net 覆盖
    - personalized_net: 仅在本地更新
    - gating: 本地训练，与CE一起反传
    """
    def __init__(self, in_channels=1, input_length=2800, num_classes=3,
                 fc_hidden=256, dropout_p=0.5):
        super().__init__()
        self.shared = Paderborn1DNet(in_channels, input_length, num_classes, fc_hidden, dropout_p)
        self.personal = Paderborn1DNet(in_channels, input_length, num_classes, fc_hidden, dropout_p)
        self.gate = GatingNet1D(in_channels)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor = None) -> torch.Tensor:
        if x2 is None:
            x2 = x1
        logits_s = self.shared(x1)
        logits_p = self.personal(x2)
        w = self.gate(x1)                     # (B,2)
        fused = w[:, 0:1] * logits_s + w[:, 1:2] * logits_p
        return fused  # logits

    # 方便客户端与服务器同步 shared 网络
    def get_shared_state(self):
        return self.shared.state_dict()

    def load_shared_state(self, state_dict, strict=True):
        self.shared.load_state_dict(state_dict, strict=strict)
