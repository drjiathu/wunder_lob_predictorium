import copy
import os
import warnings

import numpy as np
import onnx
import onnxruntime as ort
from tqdm.auto import tqdm
import torch
from torch import nn, optim
from torch.utils.data import DataLoader

from .datasets import MMapLOBDataset, StreamingLOBDataset
from .model import MyModel
from .objects import FeatureNormalizer
from .utils import memory_usage_report, set_seed

warnings.filterwarnings("ignore")
set_seed(42)


def calculate_weighted_correlation(predictions, targets):
    """计算加权相关系数"""
    predictions = np.clip(predictions, -6.0, 6.0)
    correlations = []
    for i in range(targets.shape[1]):
        y_true = targets[:, i]
        y_pred = predictions[:, i]
        # 计算权重
        weights = np.abs(y_true)
        weights = np.maximum(weights, 1e-8)
        # 加权平均
        sum_w = np.sum(weights)
        mean_true = np.sum(y_true * weights) / sum_w
        mean_pred = np.sum(y_pred * weights) / sum_w
        # 加权协方差
        dev_true = y_true - mean_true
        dev_pred = y_pred - mean_pred
        cov = np.sum(weights * dev_true * dev_pred) / sum_w
        var_true = np.sum(weights * dev_true**2) / sum_w
        var_pred = np.sum(weights * dev_pred**2) / sum_w
        # 计算相关系数
        if var_true <= 0 or var_pred <= 0:
            corr = 0.0
        else:
            corr = cov / (np.sqrt(var_true) * np.sqrt(var_pred))
        correlations.append(corr)

    return correlations, np.mean(correlations)


def export_onnx_model_safe(model, sequence_length=100, output_path="baseline.onnx"):
    """安全导出 ONNX"""
    try:
        print(f"正在导出ONNX模型到: {output_path}")
        model_cpu = copy.deepcopy(model).to("cpu")
        # 创建虚拟输入
        dummy_input = torch.randn(1, sequence_length, 32, device="cpu")
        # 导出 ONNX 模型
        torch.onnx.export(
            model_cpu,
            dummy_input,
            output_path,
            input_names=["input"],
            output_names=["output"],
            opset_version=13,
            do_constant_folding=True,
            verbose=False,
        )
        # 验证导出的模型
        onnx_model = onnx.load(output_path)
        onnx.checker.check_model(onnx_model)
        print(f"ONNX模型导出成功: {output_path}")
        # 测试
        ort_session = ort.InferenceSession(
            output_path, providers=["CPUExecutionProvider"]
        )
        ort_inputs = {ort_session.get_inputs()[0].name: dummy_input.numpy()}
        ort_outputs = ort_session.run(None, ort_inputs)
        print(f"✓ ONNX模型测试输出形状: {ort_outputs[0].shape}")
        del model_cpu  # 释放内存
        return True
    except Exception as e:
        print(f"✗ ONNX模型导出失败: {e}")
        return False


def validate(model, dataloader, criterion, device):
    """验证函数"""
    model.eval()
    total_loss = 0
    total_samples = 0
    all_predictions = []
    all_targets = []
    with torch.no_grad():
        pbar = tqdm(dataloader, desc="验证进度")
        for sequences, targets in pbar:
            sequences = sequences.to(device)
            targets = targets.to(device)
            # 前向传播
            outputs = model(sequences)
            # 计算损失
            loss = criterion(outputs, targets)
            # 统计
            batch_size = sequences.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size
            # 收集预测和真实值
            all_predictions.append(outputs.cpu().numpy())
            all_targets.append(targets.cpu().numpy())
            # 更新进度条
            avg_loss = total_loss / total_samples
            pbar.set_postfix({"val_loss": f"{avg_loss:.6f}"})
    # 合并所有批次结果
    all_predictions = np.vstack(all_predictions)
    all_targets = np.vstack(all_targets)

    return total_loss / total_samples, all_predictions, all_targets


def train_with_memory_efficiency():
    """使用内存高效策略进行训练"""
    # 配置
    config = {
        "train_path": "./datasets/train.parquet",
        "val_path": "./datasets/valid.parquet",
        "sequence_length": 100,
        "batch_size": 256,
        "hidden_size": 64,
        "num_layers": 3,
        "dropout": 0.0,
        "learning_rate": 1e-4,
        "weight_decay": 1e-5,
        "num_epochs": 5,
        "grad_clip": 0.5,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "max_train_samples": None,  # 不限制训练样本数
        "max_val_samples": None,  # 验证集使用全部
        "use_mmap": True,  # 使用内存映射
        "cache_dir": "./data_cache",  # 缓存目录
        "patience": 2,  # 早停耐心值
        "use_normalization": True,  # 使用特征归一化
        "normalizer_path": "./feature_normalizer.npz",  # 归一化参数保存路径
    }
    print("=" * 60)
    print("内存高效训练配置:")
    for k, v in config.items():
        print(f"  {k}: {v}")
    # 初始化归一化器
    normalizer = None
    if config["use_normalization"]:
        normalizer = FeatureNormalizer(eps=1e-8)
        print("初始化特征归一化器")
    # 选择数据集类型
    if config["use_mmap"]:
        print("\n使用内存映射数据集...")
        # 训练集（拟合归一化器
        train_dataset = MMapLOBDataset(
            config["train_path"],
            sequence_length=config["sequence_length"],
            train_mode=True,
            max_samples=config["max_train_samples"],
            cache_dir=config["cache_dir"],
            use_cache=True,
            normalizer=normalizer,
            fit_normalizer=True,  # 在训练集上拟合归一化器
        )
        # 保存归一化参数
        if normalizer and normalizer.is_fitted:
            normalizer.save(config["normalizer_path"])
        # 验证集（使用训练集的归一化参数
        val_dataset = MMapLOBDataset(
            config["val_path"],
            sequence_length=config["sequence_length"],
            train_mode=False,
            max_samples=config["max_val_samples"],
            cache_dir=config["cache_dir"],
            use_cache=True,
            normalizer=normalizer,  # 使用同一个归一化器
            fit_normalizer=False,  # 不重新拟合
        )
    else:
        print("\n使用流式数据集...")
        # 注意：流式数据集暂时不支持归一化
        train_dataset = StreamingLOBDataset(
            config["train_path"],
            sequence_length=config["sequence_length"],
            sample_ratio=0.5,
            max_sequences=500,
            use_parquet_direct=True,
        )
        val_dataset = StreamingLOBDataset(
            config["val_path"],
            sequence_length=config["sequence_length"],
            sample_ratio=1.0,
            max_sequences=None,
            use_parquet_direct=True,
        )
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        persistent_workers=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["batch_size"] * 2,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )
    # 初始化模型
    print("\n初始化模型...")
    model = MyModel(
        input_size=32,
        hidden_size=config["hidden_size"],
        num_layers=config["num_layers"],
        dropout=config["dropout"],
    )
    model = model.to(config["device"])
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")
    # 优化器
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )
    # 学习率调度器
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2,
        min_lr=1e-6,
        # verbose=True
    )
    criterion = nn.MSELoss()
    # 训练循环
    print(f"\n开始训练, 使用设备: {config['device']}")
    best_corr = 0.0
    best_val_loss = float("inf")
    patience_counter = 0
    train_losses = []
    val_losses = []
    val_correlations = []
    for epoch in range(1, config["num_epochs"] + 1):
        print("\n" + "=" * 50)
        print(f"Epoch {epoch}/{config['num_epochs']}")
        # 训练
        model.train()
        total_loss = 0
        total_samples = 0
        pbar = tqdm(train_loader, desc="训练进度")
        for batch_idx, (sequences, targets) in enumerate(pbar):
            sequences = sequences.to(config["device"])
            targets = targets.to(config["device"])
            # 向前传播
            optimizer.zero_grad()
            outputs = model(sequences)
            # 计算损失
            loss = criterion(outputs, targets)
            # 反向传播
            loss.backward()
            # 梯度裁剪
            if config["grad_clip"] > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
            # 参数更新
            optimizer.step()
            # 统计
            batch_size = sequences.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size
            # 更新进度条
            avg_loss = total_loss / total_samples
            pbar.set_postfix({"loss": f"{avg_loss:.6f}"})
            # 定期清理内存
            if batch_idx % 100 == 0:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        train_loss = total_loss / total_samples
        train_losses.append(train_loss)
        # 验证
        val_loss, val_predictions, val_targets = validate(
            model, val_loader, criterion, config["device"]
        )
        val_losses.append(val_loss)
        # 计算相关系数
        corrs, avg_corr = calculate_weighted_correlation(val_predictions, val_targets)
        val_correlations.append(avg_corr)
        # 学习率调整
        scheduler.step(val_loss)
        print("\n训练结果:")
        print(f" 训练损失: {train_loss:.6f}")
        print(f" 验证损失: {val_loss:.6f}")
        print(
            f" 加权相关系数: t0={corrs[0]:.6f}, t1={corrs[1]:.6f}, 平均={avg_corr:.6f}"
        )
        # 保存最佳模型
        if avg_corr > best_corr:
            best_corr = avg_corr
            # best_val_loss = val_loss
            patience_counter = 0
            # 保存 PyTorch 模型
            torch.save(model.state_dict(), "best_model_memory_efficient.pth")
            print(f" ✓ 保存最佳模型，相关系数: {best_corr:.6f}")
            # 导出ONNX模型
            success = export_onnx_model_safe(
                model, config["sequence_length"], "baseline.onnx"
            )
            if success:
                print(" ✓ ONNX模型导出成功")
        else:
            patience_counter += 1
            print(f" 早停计数器: {patience_counter}/{config['patience']}")
        # 早停检查
        if patience_counter >= config["patience"]:
            print("\n早停触发!")
            break
        # 保存检查点
        if epoch % 2 == 0 or epoch == config["num_epochs"]:
            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "train_loss": train_loss,
                "val_loss": val_loss,
                "avg_correlation": avg_corr,
            }
            torch.save(checkpoint, f"checkpoint_epoch_{epoch}.pth")
            print(f" 保存检查点到 checkpoint_epoch_{epoch}.pth")
    # 训练完成后，保存归一化参数
    if normalizer and normalizer.is_fitted:
        normalizer.save(config["normalizer_path"])
        print(f"\n归一化参数已保存到: {config['normalizer_path']}")
    if os.path.exists("best_model_memory_efficient.pth"):
        model.load_state_dict(torch.load("best_model_memory_efficient.pth"))
        model.eval()
    else:
        print("未找到最佳模型，使用当前模型进行评估")
    # 最终评估
    _, final_predictions, final_targets = validate(
        model, val_loader, criterion, config["device"]
    )
    final_corrs, final_avg_corr = calculate_weighted_correlation(
        final_predictions, final_targets
    )
    print("\n最终评估结果:")
    print(f"  t0相关系数: {final_corrs[0]:.6f}")
    print(f"  t1相关系数: {final_corrs[1]:.6f}")
    print(f"  平均相关系数: {final_avg_corr:.6f}")
    print(f"  历史最佳相关系数: {best_corr:.6f}")
    # 保存训练历史
    history = {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "val_correlations": val_correlations,
        "final_correlations": final_corrs,
        "final_avg_correlation": final_avg_corr,
        "best_correlation": best_corr,
        "config": config,
    }
    np.save("training_history_memory_efficient.npy", history)
    print("\n训练历史已保存到 'training_history_memory_efficient.npy'")
    # 保存最终模型
    torch.save(model.state_dict(), "final_model_memory_efficient.pth")
    print("最终模型已保存为 'final_model_memory_efficient.pth'")
    # 最终导出ONNX模型（确保使用最佳模型）
    print("\n导出最终ONNX模型...")
    success = export_onnx_model_safe(
        model, config["sequence_length"], "final_baseline.onnx"
    )
    if success:
        print("✓ ONNX模型导出成功")
    else:
        print("✗ ONNX模型导出失败")
    # 清理缓存
    # if os.path.exists(config['cache_dir']):
    #     import shutil
    #     shutil.rmtree(config['cache_dir'], ignore_errors=True)
    #     print(f"清理缓存目录: {config['cache_dir']}")
    print("=" * 60)
    print("所有训练流程完成！")


# if __name__ == "__main__":
#     # 先检查内存
#     memory_usage_report()
#     # 询问用户选择
#     print("\n选择训练模式:")
#     print("1. 内存映射模式 (推荐，包含特征归一化)")
#     print("2. 流式模式 (内存最少，但不支持归一化)")
#     print("3. 混合模式 (先创建缓存，然后训练，包含归一化)")
#     choice = input("请输入选择 (1/2/3, 默认1): ").strip() or "1"
#     if choice == "3":
#         # 混合模式：先创建缓存
#         print("\n步骤1: 创建内存映射缓存...")
#         # 初始化归一化器
#         normalizer = FeatureNormalizer(eps=1e-8)
#         train_dataset = MMapLOBDataset(
#             "./datasets/train.parquet",
#             sequence_length=100,
#             train_mode=True,
#             max_samples=None,
#             cache_dir="./data_cache",
#             use_cache=False,  # 强制重新创建
#             normalizer=normalizer,
#             fit_normalizer=True,
#         )
#         # 保存归一化参数
#         normalizer.save("./feature_normalizer.npz")
#         val_dataset = MMapLOBDataset(
#             "./datasets/valid.parquet",
#             sequence_length=100,
#             train_mode=False,
#             max_samples=None,
#             cache_dir="./data_cache",
#             use_cache=False,  # 强制重新创建
#             normalizer=normalizer,
#             fit_normalizer=False,
#         )
#         print("\n缓存创建完成! 开始训练...")
#         memory_usage_report()
#     # 开始训练
#     train_with_memory_efficiency()
#     # 最终内存报告
#     memory_usage_report()
