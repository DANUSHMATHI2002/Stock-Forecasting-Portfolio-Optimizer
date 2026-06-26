"""
LSTM and Prophet forecasting models.
Includes training, inference, and ensemble blending.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from prophet import Prophet
import joblib
from pathlib import Path
import logging

logger = logging.getLogger(__name__)
MODELS_DIR = Path("artifacts")
MODELS_DIR.mkdir(exist_ok=True)


class LSTMForecaster(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 128,
                 num_layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True, dropout=dropout)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :]).squeeze(1)


def train_lstm(X_train, y_train, X_val, y_val,
               epochs=50, batch_size=64, lr=1e-3) -> LSTMForecaster:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LSTMForecaster(X_train.shape[2]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    criterion = nn.HuberLoss()

    loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_train), torch.FloatTensor(y_train)),
        batch_size=batch_size, shuffle=True
    )

    best_val_loss, best_state = float("inf"), None

    for epoch in range(epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = criterion(
                model(torch.FloatTensor(X_val).to(device)),
                torch.FloatTensor(y_val).to(device)
            ).item()

        scheduler.step(val_loss)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if (epoch + 1) % 10 == 0:
            logger.info(f"Epoch {epoch+1}/{epochs} — val_loss={val_loss:.6f}")

    model.load_state_dict(best_state)
    return model


def predict_lstm(model: LSTMForecaster, X: np.ndarray) -> np.ndarray:
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        return model(torch.FloatTensor(X).to(device)).cpu().numpy()


def train_prophet(df: pd.DataFrame, sentiment: pd.Series = None) -> Prophet:
    prophet_df = df[["close"]].reset_index()
    prophet_df.columns = ["ds", "y"]
    prophet_df["ds"] = pd.to_datetime(prophet_df["ds"])

    m = Prophet(
        changepoint_prior_scale=0.05,
        seasonality_mode="multiplicative",
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
    )

    if sentiment is not None:
        sent_df = sentiment.rename("sentiment").reset_index()
        sent_df.columns = ["ds", "sentiment"]
        prophet_df = prophet_df.merge(sent_df, on="ds", how="left")
        prophet_df["sentiment"] = prophet_df["sentiment"].fillna(0)
        m.add_regressor("sentiment")

    m.fit(prophet_df)
    return m


def forecast_prophet(model: Prophet, periods: int = 30,
                     sentiment: pd.Series = None) -> pd.DataFrame:
    future = model.make_future_dataframe(periods=periods)
    if sentiment is not None:
        sent_df = sentiment.rename("sentiment").reset_index()
        sent_df.columns = ["ds", "sentiment"]
        future = future.merge(sent_df, on="ds", how="left")
        future["sentiment"] = future["sentiment"].fillna(0)
    return model.predict(future)


def blend_forecasts(lstm_preds: np.ndarray, prophet_preds: np.ndarray,
                    weight_lstm: float = 0.6) -> np.ndarray:
    return weight_lstm * lstm_preds + (1 - weight_lstm) * prophet_preds
