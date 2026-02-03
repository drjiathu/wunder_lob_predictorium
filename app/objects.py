from abc import abstractmethod
from dataclasses import dataclass
import warnings

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from .utils import new_weighted_pearson_correlation


@dataclass
class DataPoint:
    seq_ix: int
    step_in_seq: int
    need_prediction: bool
    #
    state: np.ndarray


class PredictionModel:
    """Base class for prediction models.

    This class defines the interface for prediction models.
    Any model that implements this interface can be used with the ScorerStepByStep class to
    evaluate its performance.
    """

    @abstractmethod
    def predict(self, data_point: DataPoint) -> np.ndarray:
        """Predicts the next state of the LOB.

        Args:
            data_point: The data point to predict.

        Returns:
            np.ndarray: The predicted next state of the LOB.
        """
        # return dummy prediction
        return np.zeros(2)


class ScorerStepByStep:
    def __init__(self, dataset_path: str):
        self.dataset = pd.read_parquet(dataset_path)

        # Calc feature dimension: first 3 columns are seq_ix, step_in_seq & need_prediction
        # Total columns: 3 metadata + 32 features + 2 targets = 37
        # Features are cols [3:35]
        self.dim = 2
        self.features = self.dataset.columns[3:35]
        self.targets = self.dataset.columns[35:]

    def score(self, model: PredictionModel) -> dict:
        predictions = []
        targets = []

        prediction = None

        # Iterate over numpy array for speed
        for row in tqdm(self.dataset.values):
            seq_ix = row[0]
            step_in_seq = row[1]
            need_prediction = row[2]
            lob_data = row[3:35]  # 32 features
            labels = row[35:]  # 2 targets
            #
            data_point = DataPoint(seq_ix, step_in_seq, need_prediction, lob_data)
            prediction = model.predict(data_point)

            self.check_prediction(data_point, prediction)
            if prediction is not None:
                predictions.append(prediction)
                targets.append(labels)

        # report metrics
        return self.calc_metrics(np.array(predictions), np.array(targets))

    def check_prediction(self, data_point: DataPoint, prediction: np.ndarray):
        if not data_point.need_prediction:
            if prediction is not None:
                raise ValueError(f"Prediction is not needed for {data_point}")
            return

        if prediction is None:
            raise ValueError(f"Prediction is required for {data_point}")

        if prediction.shape[0] != self.dim:
            raise ValueError(
                f"Prediction has wrong shape: {prediction.shape[0]} != {self.dim}"
            )

    def calc_metrics(self, predictions: np.ndarray, targets: np.ndarray) -> dict:
        scores = {}
        for ix_target, target_name in enumerate(self.targets):
            scores[target_name] = new_weighted_pearson_correlation(
                targets[:, ix_target], predictions[:, ix_target]
            )
        scores["weighted_pearson"] = np.mean(list(scores.values()))
        return scores


class FeatureNormalizer:
    """
    特征归一化器，保存均值和标准差用于后续推理
    """

    def __init__(self, eps: float = 1e-8):
        self.mean = None
        self.std = None
        self.eps = eps
        self.is_fitted = False

    def fit(self, data: np.ndarray) -> "FeatureNormalizer":
        """
        拟合归一化
        data: numpy array of shape (n_samples, n_features) 或 (n_samples, seq_len, n_features)
        """
        # 如果是序列数据，展平时间维度
        if len(data.shape) == 3:
            # [n_samples, seq_len, n_features] -> [n_samples * seq_len, n_features]
            data_flat = data.reshape(-1, data.shape[-1])
        else:
            data_flat = data
        self.mean = np.mean(data_flat, axis=0, dtype=np.float32)
        self.std = np.std(data_flat, axis=0, dtype=np.float32)
        self.std = np.maximum(self.std, self.eps)  # 防止除零

        # 检查是否有常数特征
        constant_features = np.sum(self.std < self.eps)
        if constant_features > 0:
            warnings.warn(f"WARNING: 发现 {constant_features} 个常数特征(标准差接近0)")
        self.is_fitted = True
        print(
            f"归一化器拟合完成 - 均值形状: {self.mean.shape}, 标准差形状: {self.std.shape}"
        )
        return self

    def transform(self, data):
        """
        应用归一化
        data: numpy.ndarray
        """
        if not self.is_fitted:
            raise ValueError("归一化器未拟合, 请先调用 `fit()` 方法")
        original_shape = data.shape
        # 如果是序列数据，展平时间维度进行归一化
        if len(original_shape) == 3:
            # [batch, seq_len, n_features] -> [batch * seq_len, n_features]
            data_flat = data.reshape(-1, original_shape[-1])
            normalized = (data_flat - self.mean) / self.std
            # 恢复原始形状
            normalized = normalized.reshape(original_shape)
        elif len(original_shape) <= 2:
            normalized = (data - self.mean) / self.std
        else:
            raise ValueError(f"error shape: {original_shape}")

        return normalized

    def inverse_transform(self, data):
        """
        应用逆归一化, 用于目标值
        data: numpy.ndarray
        """
        if not self.is_fitted:
            raise ValueError("归一化器尚未拟合")
        return data * self.std + self.mean

    def save(self, path: str):
        """保存归一化参数到文件"""
        if not self.is_fitted:
            raise ValueError("归一化器尚未拟合")
        np.savez(path, mean=self.mean, std=self.std)
        print(f"归一化参数已保存到: {path}")

    def load(self, path: str):
        """从文件加载归一化参数"""
        data = np.load(path)
        self.mean = data["mean"].astype(np.float32)
        self.std = data["std"].astype(np.float32)
        self.is_fitted = True
        print(f"归一化参数已从 {path} 加载")
        return self

    def get_params(self):
        """获取归一化参数"""
        return {"mean": self.mean, "std": self.std}
