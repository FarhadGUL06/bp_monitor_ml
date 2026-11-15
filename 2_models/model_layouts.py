import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

# Optional: TensorFlow for CNN
try:
    import tensorflow as tf
    from tensorflow.keras import layers, models
    HAS_TF = True
except ImportError:
    HAS_TF = False

def build_cnn_functional(pulse_len=128):
    if not HAS_TF: return None
    inp_wf = layers.Input(shape=(pulse_len, 1))
    x = layers.Conv1D(16, 5, activation='relu')(inp_wf)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Conv1D(32, 3, activation='relu')(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Flatten()(x)
    inp_p = layers.Input(shape=(1,))
    combined = layers.Concatenate()([x, inp_p])
    z = layers.Dense(32, activation='relu')(combined)
    out = layers.Dense(1)(z)
    model = models.Model(inputs=[inp_wf, inp_p], outputs=out)
    model.compile(optimizer='adam', loss='mae')
    return model

def train_and_predict(model_name, df_train, dfs_to_predict, features, target_col, pulse_len=128):
    """
    Trains on df_train and predicts on a list of dataframes [df1, df2, ...].
    Ensures consistent scaling and model usage.
    Returns: (list of prediction arrays)
    """
    
    # 1. Handle Deep Learning (CNN)
    if model_name == 'cnn':
        if not HAS_TF: raise ImportError("TensorFlow not found.")
        X_train_wf = np.expand_dims(np.stack(df_train['waveform'].values), -1)
        p_scaler = StandardScaler()
        X_train_p = p_scaler.fit_transform(df_train[['mean_p']])
        
        model = build_cnn_functional(pulse_len)
        model.fit([X_train_wf, X_train_p], df_train[target_col], epochs=10, batch_size=64, verbose=0)
        
        results = []
        for df in dfs_to_predict:
            X_wf = np.expand_dims(np.stack(df['waveform'].values), -1)
            X_p = p_scaler.transform(df[['mean_p']])
            preds = model.predict([X_wf, X_p], verbose=0).flatten()
            results.append(preds)
        return results

    # 2. Handle Classical ML
    X_train = df_train[features]
    
    if model_name == 'xgboost':
        model = XGBRegressor(n_estimators=150, learning_rate=0.08, max_depth=5, random_state=42)
    elif model_name == 'rf':
        model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    elif model_name == 'mlp':
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        model = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42)
        model.fit(X_train_scaled, df_train[target_col])
        
        results = []
        for df in dfs_to_predict:
            results.append(model.predict(scaler.transform(df[features])))
        return results
    else:
        raise ValueError(f"Unknown model: {model_name}")

    # XGB and RF with weights
    model.fit(X_train, df_train[target_col], sample_weight=df_train['weight'])
    
    results = []
    for df in dfs_to_predict:
        results.append(model.predict(df[features]))
    return results
