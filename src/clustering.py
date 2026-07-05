import joblib

def load_model_and_scaler(model_path, scaler_path):
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    return model, scaler

def predict_cluster(model, scaler, df_features):
    X_scaled = scaler.transform(df_features)
    return model.predict(X_scaled)