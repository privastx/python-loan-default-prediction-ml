"""Preprocessing module for credit risk features."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from src.data.load_data import CATEGORICAL_COLS, NUMERICAL_COLS, TARGET_COL


def build_preprocessing_pipeline() -> ColumnTransformer:
    """Build the full preprocessing pipeline.

    Returns:
        ColumnTransformer with imputation, encoding, and scaling steps.
    """
    numerical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='UNKNOWN')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
    ])

    grade_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='UNKNOWN')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
    ])

    home_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='UNKNOWN')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, NUMERICAL_COLS),
            ('cat', categorical_transformer,
             [c for c in CATEGORICAL_COLS if c not in ['loan_grade', 'person_home_ownership']]),
            ('grade', grade_transformer, ['loan_grade']),
            ('home', home_transformer, ['person_home_ownership']),
        ],
        remainder='drop',
        verbose_feature_names_out=False,
    )

    return preprocessor


def build_xgboost_preprocessing_pipeline() -> ColumnTransformer:
    """Build preprocessing pipeline optimized for XGBoost.

    XGBoost does not benefit from feature scaling, so this pipeline
    skips StandardScaler for numerical features while keeping the
    same input feature schema as the main pipeline.

    Returns:
        ColumnTransformer with imputation and encoding (no scaling).
    """
    numerical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='UNKNOWN')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
    ])

    grade_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='UNKNOWN')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
    ])

    home_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='UNKNOWN')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, NUMERICAL_COLS),
            ('cat', categorical_transformer,
             [c for c in CATEGORICAL_COLS if c not in ['loan_grade', 'person_home_ownership']]),
            ('grade', grade_transformer, ['loan_grade']),
            ('home', home_transformer, ['person_home_ownership']),
        ],
        remainder='drop',
        verbose_feature_names_out=False,
    )

    return preprocessor


def build_lr_preprocessing_pipeline() -> ColumnTransformer:
    """Build preprocessing pipeline optimized for Logistic Regression.

    Logistic Regression benefits from feature scaling, so this pipeline
    includes StandardScaler for numerical features. This is identical
    to the default pipeline but documented separately for clarity.

    Returns:
        ColumnTransformer with imputation, encoding, and scaling.
    """
    return build_preprocessing_pipeline()


def preprocess(df: pd.DataFrame, preprocessor: ColumnTransformer,
               drop_target: bool = True) -> np.ndarray:
    """Apply preprocessing to a DataFrame.

    Args:
        df: Input DataFrame.
        preprocessor: Fitted ColumnTransformer.
        drop_target: Whether to drop the target column.

    Returns:
        Preprocessed numpy array.
    """
    if drop_target and TARGET_COL in df.columns:
        df = df.drop(TARGET_COL, axis=1)

    return preprocessor.transform(df)


def fit_transform_data(df: pd.DataFrame) -> tuple[np.ndarray, ColumnTransformer]:
    """Fit the preprocessor and transform the data.

    Args:
        df: Input DataFrame with features and target.

    Returns:
        Tuple of (transformed array, fitted preprocessor).
    """
    preprocessor = build_preprocessing_pipeline()
    # Drop target column before fitting to avoid it appearing in feature_names_in_
    df_features = df.drop(TARGET_COL, axis=1) if TARGET_COL in df.columns else df
    X = preprocessor.fit_transform(df_features)
    return X, preprocessor


def fit_transform_data_xgboost(df: pd.DataFrame) -> tuple[np.ndarray, ColumnTransformer]:
    """Fit the XGBoost-optimized preprocessor and transform the data.

    Args:
        df: Input DataFrame with features and target.

    Returns:
        Tuple of (transformed array, fitted preprocessor).
    """
    preprocessor = build_xgboost_preprocessing_pipeline()
    df_features = df.drop(TARGET_COL, axis=1) if TARGET_COL in df.columns else df
    X = preprocessor.fit_transform(df_features)
    return X, preprocessor


def fit_transform_data_lr(df: pd.DataFrame) -> tuple[np.ndarray, ColumnTransformer]:
    """Fit the LR-optimized preprocessor and transform the data.

    Args:
        df: Input DataFrame with features and target.

    Returns:
        Tuple of (transformed array, fitted preprocessor).
    """
    preprocessor = build_lr_preprocessing_pipeline()
    df_features = df.drop(TARGET_COL, axis=1) if TARGET_COL in df.columns else df
    X = preprocessor.fit_transform(df_features)
    return X, preprocessor
