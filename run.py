from argparse import ArgumentParser
from pathlib import Path

from app.trainer import train_with_memory_efficiency
from app.datasets import MMapLOBDataset
from app.model import PredictionModel
from app.objects import FeatureNormalizer, ScorerStepByStep
from app.utils import memory_usage_report


def train():
    # 先检查内存
    memory_usage_report()
    # 询问用户选择
    print("\n选择训练模式:")
    print("1. 内存映射模式 (推荐，包含特征归一化)")
    print("2. 流式模式 (内存最少，但不支持归一化)")
    print("3. 混合模式 (先创建缓存，然后训练，包含归一化)")
    choice = input("请输入选择 (1/2/3, 默认1): ").strip() or "1"
    if choice == "3":
        # 混合模式：先创建缓存
        print("\n步骤1: 创建内存映射缓存...")
        # 初始化归一化器
        normalizer = FeatureNormalizer(eps=1e-8)
        _ = MMapLOBDataset(
            "./datasets/train.parquet",
            sequence_length=100,
            train_mode=True,
            max_samples=None,
            cache_dir="./data_cache",
            use_cache=False,  # 强制重新创建
            normalizer=normalizer,
            fit_normalizer=True,
        )
        # 保存归一化参数
        normalizer.save("./checkpoints/feature_normalizer.npz")
        _ = MMapLOBDataset(
            "./datasets/valid.parquet",
            sequence_length=100,
            train_mode=False,
            max_samples=None,
            cache_dir="./data_cache",
            use_cache=False,  # 强制重新创建
            normalizer=normalizer,
            fit_normalizer=False,
        )
        print("\n缓存创建完成! 开始训练...")
        memory_usage_report()
    # 开始训练
    train_with_memory_efficiency()
    # 最终内存报告
    memory_usage_report()


def infer():
    # Local testing
    test_file = Path().cwd() / "datasets/valid.parquet"

    if test_file.exists():
        model = PredictionModel(model_path="example_solution/baseline.onnx")
        scorer = ScorerStepByStep(test_file)

        print("Testing Vanilla GRU Baseline (ONNX)...")
        results = scorer.score(model)
        print("\nResults:")
        print(f"Mean Weighted Pearson correlation: {results['weighted_pearson']:.6f}")
        for target in scorer.targets:
            print(f"  {target}: {results[target]:.6f}")
    else:
        print("Valid parquet not found for testing.")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--train", action="store_true", help="Train the model")
    args = parser.parse_args()
    func = train if args.train else infer
    func()
