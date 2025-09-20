# client.py
import torch
from torch.utils.data import DataLoader
from torch import nn
from typing import Dict, Any
from model import ClientTwoNets
from dataset_paderborn import PaderbornDataset
from utils_comm import to_device_state_dict, pack_client_report

class Client:
    def __init__(self,
                 root_dir: str,
                 device: str = "cpu",
                 in_channels: int = 1,
                 input_length: int = 2800,
                 num_classes: int = 3,
                 batch_size: int = 32,
                 lr: float = 1e-3,
                 local_epochs: int = 1,
                 step: int = 2048):
        self.device = torch.device(device)
        self.model = ClientTwoNets(in_channels, input_length, num_classes).to(self.device)

        # 数据
        self.train_ds = PaderbornDataset(root_dir=root_dir, split="train",
                                         window_size=input_length, step=step, train_ratio=0.7)
        self.train_loader = DataLoader(self.train_ds, batch_size=batch_size,
                                       shuffle=True, num_workers=0, drop_last=False)

        # 优化器（本地更新：shared + personalized + gating 全更新）
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=1e-5)
        self.criterion = nn.CrossEntropyLoss()
        self.local_epochs = local_epochs

    # —— 每轮开始：用服务器的 global shared 覆盖本地 shared ——
    def sync_shared_from_server(self, global_shared_state: Dict[str, torch.Tensor]):
        self.model.load_shared_state(to_device_state_dict(global_shared_state, self.device))

    # —— 本地训练：仅使用 mix 输出 + 交叉熵（不含惩罚项） ——
    def train_one_round(self) -> Dict[str, Any]:
        self.model.train()
        total_loss, total_examples = 0.0, 0

        for _ in range(self.local_epochs):
            for x, y in self.train_loader:
                x = x.to(self.device)     # (B,1,L)
                y = y.to(self.device)     # (B,)

                # 两路输入：此处若只有一个通道，可直接复用同一输入
                logits = self.model(x, x)  # fused logits
                loss = self.criterion(logits, y)

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                bs = x.size(0)
                total_loss += loss.item() * bs
                total_examples += bs

        avg_loss = total_loss / max(1, total_examples)

        # 仅上传 shared 网络参数 + 本地平均CE loss + 样本数
        report = pack_client_report(shared_state=self.model.get_shared_state(),
                                    num_examples=total_examples,
                                    avg_ce_loss=avg_loss)
        return report

    def save_local(self, path: str):
        """保存客户端本地完整模型（shared + personalized + gating）"""
        payload = {
            "shared": self.model.shared.state_dict(),
            "personal": self.model.personal.state_dict(),
            "gating": self.model.gate.state_dict(),
        }
        torch.save(payload, path)