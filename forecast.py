import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from pmdarima import auto_arima

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

tf.keras.utils.set_random_seed(42)

def preprocess_data(df):
    df = df.copy()
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values(['Store', 'Date']).reset_index(drop=True)
    df = df[df['Open'] == 1].reset_index(drop=True)
    df['SKU'] = 'Store_' + df['Store'].astype(str)

    df['promotion_flag'] = df['Promo'].astype(int)

    return df

def forecast_hybrid(df_sku, horizon=30, lookback=30):
    """
    РЕАЛЬНЫЙ ГИБРИД: ARIMA прогноз + LSTM прогноз остатков
    """
    sku_name = df_sku['SKU'].iloc[0]
    df_sku = df_sku.sort_values('Date').reset_index(drop=True)

    y = df_sku['Sales'].values
    dates = df_sku['Date'].values
    exog = df_sku['promotion_flag'].values.reshape(-1, 1)

    n = len(y)
    train_size = int(n * 0.8)
    if train_size <= 2 * lookback + 20 or train_size + horizon > n:
        raise ValueError('Insufficient history for training and evaluation')

    y_train = y[:train_size].astype(float)
    regular = exog[:train_size, 0] == 0
    if regular.any():
        cap = np.quantile(y_train[regular], 0.99)
        y_train[regular] = np.minimum(y_train[regular], cap)
    y_test = y[train_size:train_size+horizon]
    dates_test = dates[train_size:train_size+horizon]
    exog_train = exog[:train_size]
    exog_test = exog[train_size:train_size+horizon]

    model_arima = auto_arima(
        y_train,
        X=exog_train,
        seasonal=True, m=7,
        start_p=0, max_p=5, start_q=0, max_q=5,
        d=None, start_P=0, max_P=2, start_Q=0, max_Q=2,
        stepwise=True, trace=False, error_action='ignore',
        suppress_warnings=True, n_fits=30
    )

    arima_forecast = model_arima.predict(n_periods=horizon, X=exog_test)
    arima_in_sample = model_arima.predict_in_sample(X=exog_train)
    arima_residuals = y_train - arima_in_sample


    lstm_forecast = np.zeros(horizon)
    lstm_trained = False

    if len(arima_residuals) > lookback + 20:
        X, y_lstm = [], []
        for i in range(lookback, len(arima_residuals)):
            X.append(arima_residuals[i-lookback:i])
            y_lstm.append(arima_residuals[i])

        X = np.array(X).reshape(-1, lookback, 1)
        y_lstm = np.array(y_lstm)

        scaler = MinMaxScaler()
        y_scaled = scaler.fit_transform(y_lstm.reshape(-1, 1)).flatten()

        X_scaled = np.zeros_like(X)
        for i in range(len(X)):
            X_scaled[i, :, 0] = scaler.transform(X[i, :, 0].reshape(-1, 1)).flatten()

        val_size = max(2, int(len(X_scaled) * 0.15))
        X_tr, X_val = X_scaled[:-val_size], X_scaled[-val_size:]
        y_tr, y_val = y_scaled[:-val_size], y_scaled[-val_size:]

        lstm_model = Sequential([
            Input(shape=(lookback, 1)),
            LSTM(32, return_sequences=True),
            Dropout(0.2),
            LSTM(16, return_sequences=False),
            Dropout(0.2),
            Dense(1)
        ])
        lstm_model.compile(optimizer=Adam(0.001), loss='mse')
        early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

        history = lstm_model.fit(
            X_tr, y_tr,
            validation_data=(X_val, y_val),
            epochs=100, batch_size=32,
            callbacks=[early_stop], verbose=0
        )

        last_seq = arima_residuals[-lookback:].copy()
        for step in range(horizon):
            seq_scaled = scaler.transform(last_seq.reshape(-1, 1)).flatten()
            X_step = seq_scaled.reshape(1, lookback, 1)
            pred_scaled = lstm_model.predict(X_step, verbose=0)[0, 0]
            pred = scaler.inverse_transform([[pred_scaled]])[0, 0]
            lstm_forecast[step] = pred
            last_seq = np.append(last_seq[1:], pred)

        lstm_trained = True
        final_loss = history.history['val_loss'][-1] if history.history['val_loss'] else 0

    else:
        raise ValueError('Insufficient history')

    if lstm_trained:
        hybrid_forecast = arima_forecast + lstm_forecast
    else:
        hybrid_forecast = arima_forecast.copy()

    sigma = np.std(arima_residuals)

    def calc_metrics(actual, pred):
        actual = np.array(actual)
        pred = np.array(pred)
        mape = np.mean(np.abs((actual - pred) / (actual + 1e-6))) * 100
        rmse = np.sqrt(mean_squared_error(actual, pred))
        mae = mean_absolute_error(actual, pred)
        return {'MAPE': round(mape, 2), 'RMSE': round(rmse, 2), 'MAE': round(mae, 2)}

    arima_metrics = calc_metrics(y_test[:horizon], arima_forecast)
    hybrid_metrics = calc_metrics(y_test[:horizon], hybrid_forecast)
    improvement = arima_metrics['MAPE'] - hybrid_metrics['MAPE']


    return {
        'sku': sku_name,
        'status': 'success',
        'dates': dates_test,
        'actual': y_test[:horizon],
        'arima_forecast': arima_forecast[:horizon],
        'hybrid_forecast': hybrid_forecast[:horizon],
        'lstm_forecast': lstm_forecast[:horizon] if lstm_trained else None,
        'ci_lower': hybrid_forecast - 1.96 * sigma,
        'ci_upper': hybrid_forecast + 1.96 * sigma,
        'metrics': {'ARIMA': arima_metrics, 'HYBRID': hybrid_metrics},
        'improvement': improvement,
        'lstm_trained': lstm_trained
    }


if __name__ == '__main__':
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument('csv', type=Path)
    parser.add_argument('--stores', type=int, default=1, choices=range(1, 31))
    args = parser.parse_args()
    columns = ['Store', 'Date', 'Open', 'Sales', 'Promo', 'StateHoliday']
    data = pd.read_csv(args.csv, usecols=columns, dtype={'StateHoliday': str})
    for store in range(1, args.stores + 1):
        frame = preprocess_data(data[data.Store == store])
        result = forecast_hybrid(frame)
        print(store, result['metrics'], flush=True)
        pd.DataFrame({
            'date': result['dates'],
            'actual': result['actual'],
            'arima': result['arima_forecast'],
            'hybrid': result['hybrid_forecast'],
        }).to_csv(f'store_{store}.csv', index=False)
