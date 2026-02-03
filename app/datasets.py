import gc
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from tqdm.auto import tqdm

import torch
from torch.utils.data import Dataset


class MMapLOBDataset(Dataset):
    """
    使用内存映射 (mmap) 处理大型 LOB 数据集, 用于处理大文件
    添加特征归一化支持
    """

    def __init__(
        self,
        parquet_path: str,
        sequence_length: int = 100,
        train_mode: bool = True,
        max_samples=None,
        cache_dir="./data_cache",
        use_cache=True,
        normalizer=None,
        fit_normalizer=False,
    ):
        """初始化数据集
        :param parquet_path: Parquet 文件路径
        :param sequence_length: 输入序列长度
        :param train_mode: 训练模式 True 或验证模式 False
        :param max_samples: 最大样本数限制 (None 表示全部)
        :param cache_dir: 缓存目录
        :param use_cache: 是否使用缓存
        :param normalizer: 特征归一化器 (None 表示创建新的)
        :param fit_normalizer: 是否在训练模式下拟合归一化器
        """
        self.sequence_length = sequence_length
        self.train_mode = train_mode
        self.max_samples = max_samples
        self.cache_dir = Path(cache_dir)
        self.use_cache = use_cache
        self.normalizer = normalizer
        self.fit_normalizer = fit_normalizer
        # 创建缓存目录
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        # 缓存文件名（包含归一化信息）
        base_name = Path(parquet_path).stem
        cache_suffix = "norm" if normalizer else "raw"
        self.cache_prefix = f"{base_name}_{sequence_length}_{cache_suffix}"
        # 获取或创建内存映射数据
        self.indices, self.seq_info, self.feature_mmap, self.target_mmap = (
            self._prepare_mmap_data(parquet_path)
        )
        print(f"数据集初始化完成: {len(self.indices)} 个样本")
        print(f"特征内存映射形状: {self.feature_mmap.shape}")
        print(f"目标内存映射形状: {self.target_mmap.shape}")

    def _prepare_mmap_data(self, parquet_path: str):
        """准备内存映射数据, 支持特征归一化"""
        # cache_suffix = "norm" if self.normalizer else "raw"
        cache_file = self.cache_dir / f"{self.cache_prefix}_info.npz"
        # 检查缓存
        if self.use_cache and cache_file.exists():
            print(f"从缓存加载数据: {cache_file}")
            # cache_data = np.load(cache_file, allow_pickle=True)
            with np.load(cache_file, allow_pickle=True) as cache_data:
                indices = cache_data["indices"]
                seq_info = cache_data["seq_info"].item()
            # 加载内存映射文件
            feature_mmap = np.load(
                self.cache_dir / f"{self.cache_prefix}_features.npy",
                mmap_mode="r",
            )
            target_mmap = np.load(
                self.cache_dir / f"{self.cache_prefix}_targets.npy",
                mmap_mode="r",
            )
            return indices, seq_info, feature_mmap, target_mmap
        # 需要处理原始数据
        print("处理原始数据并创建内存映射缓存...")
        # 读取元数据
        df = pd.read_parquet(parquet_path)
        feature_cols = df.columns[3:35]  # 32个特征
        target_cols = df.columns[35:]  # 最后两列是目标值
        # 获取所有序列 ID
        seq_ids = df["seq_ix"].unique()
        print(f"原始数据集序列总数: {len(seq_ids)}")
        # 收集所有需要预测的样本
        all_samples = []
        seq_info_dict = {}
        for seq_id in tqdm(seq_ids, desc="处理序列"):
            # 获取序列数据
            seq_mask = df["seq_ix"] == seq_id
            seq_data = df[seq_mask]
            # 获取需要预测的步骤
            pred_mask = seq_data["need_prediction"].values
            pred_indices = np.where(pred_mask)[0]
            if len(pred_indices) == 0:
                continue
            # 存储序列信息
            seq_start = len(all_samples)
            seq_info_dict[seq_id] = {
                "start_idx": seq_start,
                "num_samples": len(pred_indices),
                "features": seq_data[feature_cols].values.astype(np.float32),
                "targets": seq_data[target_cols].values.astype(np.float32),
                "pred_indices": pred_indices,
            }
            # 为每个预测步骤添加样本索引
            for step_idx in pred_indices:
                all_samples.append((seq_id, step_idx))
        # 创建样本索引数组
        indices = np.array(
            [
                (info["start_idx"] + i)
                for info in seq_info_dict.values()
                for i in range(info["num_samples"])
            ]
        )
        # 如果设置了大样本数，进行采样
        if self.max_samples and len(indices) > self.max_samples:
            selelct_indices = np.random.choice(
                indices, size=self.max_samples, replace=False
            )
            indices = np.sort(selelct_indices)
            print(f"采样后的样本数: {len(indices)}")
        # 准备内存映射数组
        num_samples = len(indices)
        # 特征数组: [num_samples, sequence_length, 32]
        feature_shape = (num_samples, self.sequence_length, 32)
        feature_file = self.cache_dir / f"{self.cache_prefix}_features.npy"
        # 目标数组: [num_samples, 2]
        target_shape = (num_samples, 2)
        target_file = self.cache_dir / f"{self.cache_prefix}_targets.npy"
        # 如何需要拟合归一化，收集所有特征
        all_features_for_fitting = []
        if self.fit_normalizer and self.normalizer:
            print("收集特征用于归一化拟合...")
            for seq_info in tqdm(seq_info_dict.values(), desc="收集特征"):
                all_features_for_fitting.append(seq_info["features"])
            if all_features_for_fitting:
                all_features = np.vstack(all_features_for_fitting)
                self.normalizer.fit(all_features)
                print("归一化器拟合完成")
        # 创建内存映射文件
        print(f"创建特征内存映射文件: {feature_file}")
        feature_mmap = np.lib.format.open_memmap(
            feature_file,
            dtype="float32",
            mode="w+",
            shape=feature_shape,
        )
        print(f"创建目标内存映射文件: {target_file}")
        target_mmap = np.lib.format.open_memmap(
            target_file,
            dtype="float32",
            mode="w+",
            shape=target_shape,
        )
        # 填充数据
        print("填充内存映射数据...")
        sample_idx = 0
        for seq_id, seq_info in tqdm(seq_info_dict.items(), desc="填充数据"):
            features = seq_info["features"]
            targets = seq_info["targets"]
            pred_indices = seq_info["pred_indices"]
            # 如果需要归一化，对特征进行归一化
            if self.normalizer and self.normalizer.is_fitted:
                features = self.normalizer.transform(features)
            for step_idx in pred_indices:
                if sample_idx >= num_samples:
                    break
                # 获取序列窗口
                start_idx = max(0, step_idx - self.sequence_length + 1)
                end_idx = step_idx + 1
                sequences = features[start_idx:end_idx]
                # 如果序列长度不足，用零填充
                if len(sequences) < self.sequence_length:
                    padding = np.zeros(
                        (self.sequence_length - len(sequences), 32), dtype=np.float32
                    )
                    sequences = np.vstack([padding, sequences])
                # 目标值
                target = targets[step_idx]
                # 存储到内存映射
                feature_mmap[sample_idx] = sequences
                target_mmap[sample_idx] = target
                sample_idx += 1
        # 保存索引和序列信息
        np.savez(cache_file, indices=indices, seq_info=seq_info_dict)
        print("内存映射缓存文件创建完成!")
        print(f"特征文件大小: {feature_file.stat().st_size / 1024**3:.2f} GB")
        print(f"目标文件大小: {target_file.stat().st_size / 1024**2:.2f} MB")
        # 重新以只读模式打开
        feature_mmap = np.load(feature_file, mmap_mode="r")
        target_mmap = np.load(target_file, mmap_mode="r")
        # 清理内存
        del df
        gc.collect()
        return indices, seq_info_dict, feature_mmap, target_mmap

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx) -> tuple[torch.FloatTensor, torch.FloatTensor]:
        # 从内存映射中读取数据
        sample_idx = self.indices[idx]
        sequence = self.feature_mmap[sample_idx].copy()  # 需要复制到内存
        target = self.target_mmap[sample_idx].copy()  # 需要复制到内存
        return (torch.FloatTensor(sequence), torch.FloatTensor(target))

    def get_subset(self, ratio=1.0, seed=42) -> Dataset:
        """获取数据集的子集(用于小规模实验)"""
        if ratio >= 1.0:
            return self
        np.random.seed(seed)
        subset_size = int(len(self) * ratio)
        subset_indices = np.random.choice(len(self), size=subset_size, replace=False)

        class SubsetDataset(Dataset):
            def __init__(self, parent, indices):
                self.parent = parent
                self.indices = indices

            def __len__(self) -> int:
                return len(self.indices)

            def __getitem__(self, idx) -> tuple[torch.FloatTensor, torch.FloatTensor]:
                return self.parent[self.indices[idx]]

        return SubsetDataset(self, subset_indices)


class StreamingLOBDataset(Dataset):
    """流式加载LOB数据集 - 按需从磁盘读取，避免内存占用过大"""

    def __init__(
        self,
        parquet_path,
        sequence_length=100,
        sample_ratio=1.0,
        max_sequences=100,
        use_parquet_direct=True,
    ):
        """流式加载LOB数据集

        Args:
            parquet_path: Parquet文件路径
            sequence_length: 输入序列长度
            sample_ratio: 采样比例(0<ratio<=1)
            max_sequences: 最大序列数(用于调试)
            use_parquet_direct: 直接使用parquet文件(内存最少)
        """
        self.parquet_path = parquet_path
        self.sequence_length = sequence_length
        self.sample_ratio = sample_ratio
        self.max_sequences = max_sequences
        self.use_parquet_direct = use_parquet_direct
        # 读取元数据（最小内存使用）
        if use_parquet_direct:
            self.parquet_file = pq.ParquetFile(parquet_path)
            # 获取序列信息
            self._prepare_sequence_info()
        else:
            # 传统方式（更多内存占用）
            self.df = pd.read_parquet(parquet_path)
            self._prepare_sequence_from_df()

    def _prepare_sequence_info(self):
        """准备序列信息（最小内存）"""
        print("收集序列信息(最小内存模式)...")
        # 获取所有唯一序列 ID
        seq_ids = set()
        batch_indices = []
        for i, batch in enumerate(
            tqdm(self.parquet_file.iter_batches(batch_size=10_000))
        ):
            batch_df = batch.to_pandas()
            unique_seq = batch_df["seq_ix"].unique()
            seq_ids.update(unique_seq)
            # 记录哪些批次包含哪些序列
            for seq_id in unique_seq:
                batch_indices.append((i, seq_id))
        self.seq_ids = list(seq_ids)
        # 采样序列
        if self.max_sequences and len(self.seq_ids) > self.max_sequences:
            self.seq_ids = np.random.choice(
                self.seq_ids, size=self.max_sequences, replace=False
            ).tolist()
        print(f"选定的序列数: {len(self.seq_ids)}")
        # 收集所有样本索引
        self.samples = []
        # 为每个选定序列收集需要预测的步骤
        for batch_idx, seq_id in tqdm(batch_indices, desc="收集样本索引"):
            if seq_id not in self.seq_ids:
                continue
            # 读取该批次数据
            batch = self.parquet_file.read_row_group(batch_idx).to_pandas()
            seq_data = batch[batch["seq_ix"] == seq_id]
            if len(seq_data) == 0:
                continue
            # 获取所需要预测的步骤
            pred_mask = seq_data["need_prediction"].values
            pred_indices = np.where(pred_mask)[0]
            # 对预测步骤进行采样
            if self.sample_ratio < 1.0 and len(pred_indices) > 0:
                n_samples = max(1, int(len(pred_indices) * self.sample_ratio))
                pred_indices = np.random.choice(
                    pred_indices, size=n_samples, replace=False
                )
            # 添加样本索引
            for step_idx in pred_indices:
                self.samples.append(
                    {
                        "seq_id": seq_id,
                        "step_idx": step_idx,
                        "batch_idx": batch_idx,
                        "row_in_batch": step_idx,  # 简化 实际需要计算行索引
                    }
                )
        print(f"总样本数: {len(self.samples)}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx) -> tuple[torch.FloatTensor, torch.FloatTensor]:
        sample_info = self.samples[idx]
        if self.use_parquet_direct:
            # 从 parquet 文件直接读取
            batch = self.parquet_file.read_row_group(
                sample_info["batch_idx"]
            ).to_pandas()
            seq_data = batch[batch["seq_ix"] == sample_info["seq_id"]]
        else:
            # 从内存中的 DataFrame 读取
            seq_data = self.df[self.df["seq_ix"] == sample_info["seq_id"]]
        # 获取特征和目标
        features = seq_data.iloc[:, 3:35].values.astype(np.float32)
        targets = seq_data.iloc[:, 35:].values.astype(np.float32)
        step_idx = sample_info["step_idx"]
        # 构建序列窗口
        start_idx = max(0, step_idx - self.sequence_length + 1)
        end_idx = step_idx + 1
        sequence = features[start_idx:end_idx]
        # 填充
        if len(sequence) < self.sequence_length:
            padding = np.zeros(
                (self.sequence_length - len(sequence), 32), dtype=np.float32
            )
            sequence = np.vstack([padding, sequence])
        # 目标值
        target = targets[step_idx]

        return (torch.FloatTensor(sequence), torch.FloatTensor(target))
