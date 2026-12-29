"""
Preprocessing Pipeline for Shaurya Gaur (2023) Baseline Replication.
Paper / Thesis: "Mood-Dynamic Playlist: Interpolating a Path of Emotions Using a KNN Algorithm"

Supports both strict Gaur §6.2 outlier handling (`outlier_mode="kbins"`) and
continuous IQR clipping recommended by Gaur §9.4 (`outlier_mode="iqr_clip"`):
  - `pca_order="after"` (default): PowerTransformer(yeo-johnson) -> outlier -> MinMax[-1, 1] -> [PCA -> MinMax[-1, 1]]
  - `pca_order="before"`: [PCA] -> PowerTransformer(yeo-johnson) -> outlier -> MinMax[-1, 1]

Valence and Arousal remain untouched in linear [-1, 1] scale (matching Gaur §6.1 Fig. 8).
"""

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import KBinsDiscretizer, MinMaxScaler, PowerTransformer


class GaurPreprocessor:
    """Leak-free preprocessing pipeline supporting Gaur (2023) §6.2 and §9.4 variants."""

    def __init__(
        self,
        n_pca_components: int = 12,
        iqr_multiplier: float = 5.5,
        n_bins: int = 20,
        outlier_mode: str = "iqr_clip",
        pca_order: str = "after",
        use_pca: bool = True,
        random_state: int = 42,
    ):
        if outlier_mode not in {"kbins", "iqr_clip"}:
            raise ValueError(f"Invalid outlier_mode '{outlier_mode}'. Choose 'kbins' or 'iqr_clip'.")
        if pca_order not in {"after", "before"}:
            raise ValueError(f"Invalid pca_order '{pca_order}'. Choose 'after' or 'before'.")

        self.n_pca_components = n_pca_components
        self.iqr_multiplier = iqr_multiplier
        self.n_bins = n_bins
        self.outlier_mode = outlier_mode
        self.pca_order = pca_order
        self.use_pca = use_pca
        self.random_state = random_state

        self.iqr_bounds_: Dict[str, Tuple[float, float]] = {}
        self.array_clip_bounds_: Dict[int, Tuple[float, float]] = {}
        self.kbins_transformers_: Dict[int, KBinsDiscretizer] = {}
        self.discretized_col_indices_: List[int] = []
        self.power_transformer = PowerTransformer(method="yeo-johnson")
        self.pre_pca_scaler = MinMaxScaler(feature_range=(-1.0, 1.0))
        self.pca = PCA(n_components=self.n_pca_components, random_state=self.random_state)
        self.minmax_scaler = MinMaxScaler(feature_range=(-1.0, 1.0))
        self.is_fitted = False

    def fit_iqr_bounds(self, df: pd.DataFrame, feature_cols: List[str]) -> Dict[str, Tuple[float, float]]:
        """Computes and stores per-feature IQR clipping bounds strictly from training data."""
        bounds: Dict[str, Tuple[float, float]] = {}
        for col in feature_cols:
            q1 = float(df[col].quantile(0.25))
            q3 = float(df[col].quantile(0.75))
            iqr = q3 - q1
            if iqr == 0.0:
                continue
            bounds[col] = (q1 - self.iqr_multiplier * iqr, q3 + self.iqr_multiplier * iqr)
        self.iqr_bounds_ = bounds
        return bounds

    def apply_iqr_clipping(self, df: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
        """Clips extreme outliers outside fitted [Q1 - mult*IQR, Q3 + mult*IQR] bounds."""
        df_clean = df.copy()
        for col in feature_cols:
            if col in self.iqr_bounds_:
                lower_bound, upper_bound = self.iqr_bounds_[col]
                df_clean[col] = np.clip(df_clean[col], lower_bound, upper_bound)
        return df_clean

    def _fit_apply_outlier_step(self, matrix: np.ndarray) -> np.ndarray:
        """Fits and applies either Gaur §6.2 KBinsDiscretizer(20) or IQR clipping on numeric matrix."""
        out = matrix.astype(np.float64, copy=True)
        self.array_clip_bounds_ = {}
        self.kbins_transformers_ = {}
        self.discretized_col_indices_ = []

        for idx in range(out.shape[1]):
            col = out[:, idx]
            q1 = float(np.quantile(col, 0.25))
            q3 = float(np.quantile(col, 0.75))
            iqr = q3 - q1
            if iqr == 0.0:
                continue

            if self.outlier_mode == "kbins":
                # Gaur §6.2: extreme outliers stray > 5.5 * IQR from the median.
                median = float(np.median(col))
                has_extreme = bool(np.any(np.abs(col - median) > self.iqr_multiplier * iqr))
                if has_extreme and np.unique(col).size > 1:
                    discretizer = KBinsDiscretizer(
                        n_bins=self.n_bins,
                        encode="ordinal",
                        strategy="uniform",
                    )
                    out[:, idx] = discretizer.fit_transform(col.reshape(-1, 1)).ravel()
                    self.kbins_transformers_[idx] = discretizer
                    self.discretized_col_indices_.append(idx)
            else:
                low = q1 - self.iqr_multiplier * iqr
                high = q3 + self.iqr_multiplier * iqr
                self.array_clip_bounds_[idx] = (low, high)
                out[:, idx] = np.clip(col, low, high)

        return out

    def _apply_fitted_outlier_step(self, matrix: np.ndarray) -> np.ndarray:
        """Applies fitted outlier handling strictly from training parameters (zero leakage)."""
        out = matrix.astype(np.float64, copy=True)
        if self.outlier_mode == "kbins":
            for idx, discretizer in self.kbins_transformers_.items():
                out[:, idx] = discretizer.transform(out[:, idx].reshape(-1, 1)).ravel()
        else:
            for idx, (low, high) in self.array_clip_bounds_.items():
                out[:, idx] = np.clip(out[:, idx], low, high)
        return out

    def _output_cols(self, raw_cols: List[str]) -> List[str]:
        if self.use_pca:
            n_comps = int(self.pca.n_components_)
            return [f"pca_{i}" for i in range(n_comps)]
        return [f"feat_{i}" for i in range(len(raw_cols))]

    def fit_transform(
        self,
        df: pd.DataFrame,
        audio_feature_cols: List[str],
        va_cols: Tuple[str, str] = ("valence", "arousal"),
    ) -> Tuple[pd.DataFrame, List[str]]:
        """Fits transformers strictly on `df` and leaves V-A untouched in [-1, 1]."""
        self.fit_iqr_bounds(df, audio_feature_cols)
        raw_audio = df[audio_feature_cols].to_numpy(dtype=np.float64)

        if self.pca_order == "before":
            working = raw_audio
            if self.use_pca:
                n_comps = min(self.n_pca_components, working.shape[1])
                self.pca.n_components = n_comps
                working = self.pca.fit_transform(working)
            transformed = self.power_transformer.fit_transform(working)
            outlier_fixed = self._fit_apply_outlier_step(transformed)
            scaled = self.minmax_scaler.fit_transform(outlier_fixed)
        else:
            transformed = self.power_transformer.fit_transform(raw_audio)
            outlier_fixed = self._fit_apply_outlier_step(transformed)
            if self.use_pca:
                pre_scaled = self.pre_pca_scaler.fit_transform(outlier_fixed)
                n_comps = min(self.n_pca_components, pre_scaled.shape[1])
                self.pca.n_components = n_comps
                projected = self.pca.fit_transform(pre_scaled)
                scaled = self.minmax_scaler.fit_transform(projected)
            else:
                scaled = self.minmax_scaler.fit_transform(outlier_fixed)

        out_cols = self._output_cols(audio_feature_cols)
        df_audio = pd.DataFrame(scaled, columns=out_cols, index=df.index)

        result_df = df[["track_id", "song_title", "artist_name", va_cols[0], va_cols[1]]].copy()
        result_df[va_cols[0]] = np.clip(result_df[va_cols[0]].astype(float), -1.0, 1.0)
        result_df[va_cols[1]] = np.clip(result_df[va_cols[1]].astype(float), -1.0, 1.0)
        result_df = pd.concat([result_df, df_audio], axis=1)
        self.is_fitted = True
        return result_df, out_cols

    def transform(
        self,
        df: pd.DataFrame,
        audio_feature_cols: List[str],
        va_cols: Tuple[str, str] = ("valence", "arousal"),
    ) -> Tuple[pd.DataFrame, List[str]]:
        """Transforms unseen validation/test data using fitted training parameters (zero leakage)."""
        if not self.is_fitted:
            raise ValueError("Preprocessor has not been fitted yet. Call fit_transform on training data first.")

        raw_audio = df[audio_feature_cols].to_numpy(dtype=np.float64)
        if self.pca_order == "before":
            working = self.pca.transform(raw_audio) if self.use_pca else raw_audio
            transformed = self.power_transformer.transform(working)
            outlier_fixed = self._apply_fitted_outlier_step(transformed)
            scaled = self.minmax_scaler.transform(outlier_fixed)
        else:
            transformed = self.power_transformer.transform(raw_audio)
            outlier_fixed = self._apply_fitted_outlier_step(transformed)
            if self.use_pca:
                pre_scaled = self.pre_pca_scaler.transform(outlier_fixed)
                projected = self.pca.transform(pre_scaled)
                scaled = self.minmax_scaler.transform(projected)
            else:
                scaled = self.minmax_scaler.transform(outlier_fixed)

        out_cols = self._output_cols(audio_feature_cols)
        df_audio = pd.DataFrame(scaled, columns=out_cols, index=df.index)

        result_df = df[["track_id", "song_title", "artist_name", va_cols[0], va_cols[1]]].copy()
        result_df[va_cols[0]] = np.clip(result_df[va_cols[0]].astype(float), -1.0, 1.0)
        result_df[va_cols[1]] = np.clip(result_df[va_cols[1]].astype(float), -1.0, 1.0)
        result_df = pd.concat([result_df, df_audio], axis=1)
        return result_df, out_cols

    def get_explained_variance_ratio(self) -> np.ndarray:
        """Returns the variance ratio explained by PCA components (empty array when use_pca=False)."""
        if not self.is_fitted:
            raise ValueError("Preprocessor has not been fitted yet.")
        if not self.use_pca:
            return np.array([], dtype=np.float64)
        return self.pca.explained_variance_ratio_
