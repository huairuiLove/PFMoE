import torch
import time
from server import Server
from client import Client
from utils_comm import to_device_state_dict


def main():
    # 设备设置：使用 CPU
    device = torch.device("cuda")

    # 数据目录
    root_dir = "./archive"  # 修改为你的数据路径

    # 初始化服务器
    server = Server(device=device, input_length=2800, num_classes=3)

    # 初始化客户端
    client = Client(root_dir=root_dir, device=device, input_length=2800, num_classes=3,
                    batch_size=32, local_epochs=3)  # 客户端每次训练 3 个 epoch

    # 训练轮数（3 次聚合，即总共 9 epoch）
    total_rounds = 3
    print(f"Training will run for {total_rounds} global aggregations")

    # 每次训练结束后的日志
    aggregation_logs = []

    for round_num in range(1, total_rounds + 1):
        print(f"\n=== Global Aggregation Round {round_num} ===")

        # 客户端下载全局共享模型
        global_shared_state = server.get_global_shared_state()
        client.sync_shared_from_server(global_shared_state)

        # 每个客户端训练 3 个 epoch
        start_time = time.time()
        report = client.train_one_round()

        # 上传客户端的训练结果
        logs = server.update_global([report])
        aggregation_logs.append(logs)

        # 聚合完成后输出日志
        print(f"Round {round_num} aggregation logs:", logs)

        # 每 3 个轮次后保存一次模型
        if round_num == total_rounds:
            print("\nTraining complete! Saving models...")

            # 保存客户端本地模型
            client.save_local(f"client_local_epoch_{round_num}.pt")
            # 保存服务器的全局模型
            server.save_global(f"server_global_epoch_{round_num}.pt")
            print(f"Models saved: client_local_epoch_{round_num}.pt, server_global_epoch_{round_num}.pt")

        # 每轮训练后显示用时
        round_time = time.time() - start_time
        print(f"Round {round_num} training time: {round_time:.2f} seconds")


if __name__ == "__main__":
    main()
