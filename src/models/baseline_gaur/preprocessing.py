"""
Preprocessing Pipeline for Shaurya Gaur (2023) Baseline Replication.
Paper / Thesis: "Mood-Dynamic Playlist: Interpolating a Path of Emotions Using a KNN Algorithm"

Steps implemented:
1. IQR Outlier Clipping (values outside [Q1 - 5.5*IQR, Q3 + 5.5*IQR] clipped to fitted bounds)
2. Yeo-Johnson Power Transformation for feature normality
3. Principal Component Analysis (PCA) to reduce audio feature dimensions to 12
4. Feature normalization using MinMaxScaler to [-1, 1] range
5. Preservation of raw Valence and Arousal coordinates in [-1, 1]
"""

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler, PowerTransformer


class GaurPreprocessor:
    """
    Implements the preprocessing pipeline described in Gaur (2023) Section 3.2
    with leak-free fitted IQR outlier clipping bounds for transform().
    """
    def __init__(self, n_pca_components: int = 12, iqr_multiplier: float = 5.5, n_bins: int = 20):
        self.n_pca_components = n_pca_components
        self.iqr_multiplier = iqr_multiplier
        self.n_bins = n_bins  # retained for backwards-compatible signature

        self.iqr_bounds_: Dict[str, Tuple[float, float]] = {}
        self.power_transformer = PowerTransformer(method='yeo-johnson')
        self.pca = PCA(n_components=self.n_pca_components, random_state=42)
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
            lower_bound = q1 - self.iqr_multiplier * iqr
            upper_bound = q3 + self.iqr_multiplier * iqr
            bounds[col] = (lower_bound, upper_bound)
        self.iqr_bounds_ = bounds
        return bounds

    def apply_iqr_clipping(self, df: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
        """
        Clips extreme outliers outside fitted [Q1 - 5.5*IQR, Q3 + 5.5*IQR] bounds
        to stabilize variance before Yeo-Johnson power transform.
        """
        df_clean = df.copy()
        for col in feature_cols:
            if col in self.iqr_bounds_:
                lower_bound, upper_bound = self.iqr_bounds_[col]
                df_clean[col] = np.clip(df_clean[col], lower_bound, upper_bound)
        return df_clean

    def fit_transform(self, df: pd.DataFrame, audio_feature_cols: List[str], va_cols: Tuple[str, str] = ('valence', 'arousal')) -> Tuple[pd.DataFrame, List[str]]:
        """
        Fits IQR clipping bounds and transformers on audio features, runs PCA to 12 dims,
        scales to [-1, 1], and ensures V-A columns remain bounded in [-1, 1].

        Returns:
            df_transformed: DataFrame containing song metadata, valence, arousal, and pca_0..pca_11 features.
            pca_feature_names: List of column names for the 12 PCA features.
        """
        self.fit_iqr_bounds(df, audio_feature_cols)
        df_processed = self.apply_iqr_clipping(df, audio_feature_cols)

        # 1. Yeo-Johnson Power Transformation
        audio_data = df_processed[audio_feature_cols].values
        audio_transformed = self.power_transformer.fit_transform(audio_data)

        # 2. PCA to 12 components
        n_comps = min(self.n_pca_components, len(audio_feature_cols))
        self.pca.n_components = n_comps
        audio_pca = self.pca.fit_transform(audio_transformed)

        # 3. MinMaxScaler to [-1, 1]
        audio_scaled = self.minmax_scaler.fit_transform(audio_pca)

        pca_feature_names = [f"pca_{i}" for i in range(n_comps)]
        df_pca = pd.DataFrame(audio_scaled, columns=pca_feature_names, index=df.index)

        # Ensure metadata and V-A columns are preserved
        result_df = df[['track_id', 'song_title', 'artist_name', va_cols[0], va_cols[1]]].copy()
        result_df[va_cols[0]] = np.clip(result_df[va_cols[0]].astype(float), -1.0, 1.0)
        result_df[va_cols[1]] = np.clip(result_df[va_cols[1]].astype(float), -1.0, 1.0)

        result_df = pd.concat([result_df, df_pca], axis=1)
        self.is_fitted = True

        return result_df, pca_feature_names

    def transform(self, df: pd.DataFrame, audio_feature_cols: List[str], va_cols: Tuple[str, str] = ('valence', 'arousal')) -> Tuple[pd.DataFrame, List[str]]:
        """
        Transforms unseen validation or test data using parameters fitted on the training set (Zero Data Leakage).
        Applies fitted IQR bounds, Yeo-Johnson lambdas, PCA projection matrix, and MinMax scaling bounds.
        """
        if not self.is_fitted:
            raise ValueError("Preprocessor has not been fitted yet. Call fit_transform on training data first.")

        df_processed = self.apply_iqr_clipping(df, audio_feature_cols)
        
        audio_data = df_processed[audio_feature_cols].values
        audio_transformed = self.power_transformer.transform(audio_data)
        audio_pca = self.pca.transform(audio_transformed)
        audio_scaled = self.minmax_scaler.transform(audio_pca)
        
        n_comps = self.pca.n_components_
        pca_feature_names = [f"pca_{i}" for i in range(n_comps)]
        df_pca = pd.DataFrame(audio_scaled, columns=pca_feature_names, index=df.index)
        
        result_df = df[['track_id', 'song_title', 'artist_name', va_cols[0], va_cols[1]]].copy()
        result_df[va_cols[0]] = np.clip(result_df[va_cols[0]].astype(float), -1.0, 1.0)
        result_df[va_cols[1]] = np.clip(result_df[va_cols[1]].astype(float), -1.0, 1.0)
        
        result_df = pd.concat([result_df, df_pca], axis=1)
        return result_df, pca_feature_names

    def get_explained_variance_ratio(self) -> np.ndarray:
        """Returns the variance ratio explained by PCA components."""
        if not self.is_fitted:
            raise ValueError("Preprocessor has not been fitted yet.")
        return self.pca.explained_variance_ratio_
