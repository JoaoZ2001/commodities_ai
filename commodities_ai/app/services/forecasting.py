
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
import math

class ForecastingService:
    def __init__(self, look_back=10):
        self.look_back = look_back
        self.feature_scaler = MinMaxScaler(feature_range=(0, 1))
        self.target_scaler = MinMaxScaler(feature_range=(0, 1))
        self.model = None

    def prepare_data(self, df):
        """
        Prepares data for LSTM training.
        Assuming 'Close' is the target, and other columns are features.
        """
        # Define features and target
        # We will use all calculated features for input
        features = df.drop(columns=['Close', 'High', 'Low', 'Volume', 'day_of_week', 'month', 'day_of_year'])
        target = df[['Close']]
        
        # Scale features and target separately
        scaled_features = self.feature_scaler.fit_transform(features)
        scaled_target = self.target_scaler.fit_transform(target)
        
        # Combine scaled data
        # We need to ensure we align the shapes correctly for sequences
        # Return scaled arrays and column names for reference if needed
        return scaled_features, scaled_target

    def create_sequences(self, features, target):
        X, y = [], []
        for i in range(len(features) - self.look_back):
            X.append(features[i:(i + self.look_back)])
            y.append(target[i + self.look_back])
        return np.array(X), np.array(y)

    def build_model(self, input_shape):
        """
        Builds a Bidirectional LSTM model.
        """
        model = tf.keras.models.Sequential([
            tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(128, return_sequences=True), input_shape=input_shape),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(64, return_sequences=False)),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(32, activation='relu'),
            tf.keras.layers.Dense(1)
        ])
        
        model.compile(optimizer='adam', loss='mean_squared_error')
        return model

    def train_model(self, X_train, y_train, X_val, y_val, epochs=50, batch_size=32):
        """
        Trains the model with EarlyStopping and ModelCheckpoint.
        """
        early_stopping = tf.keras.callbacks.EarlyStopping(
            monitor='val_loss', 
            patience=10, 
            restore_best_weights=True
        )
        
        # In a real app we might want to save checkpoints to disk, 
        # but for this dynamic Streamlit app, we keep it in memory or tmp.
        
        history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=(X_val, y_val),
            callbacks=[early_stopping],
            verbose=1
        )
        return history

    def evaluate_model(self, X_test, y_test):
        """
        Evaluates the model and returns metrics.
        """
        predictions = self.model.predict(X_test)
        
        # Inverse transform to get actual prices
        y_test_inv = self.target_scaler.inverse_transform(y_test)
        predictions_inv = self.target_scaler.inverse_transform(predictions)
        
        rmse = math.sqrt(mean_squared_error(y_test_inv, predictions_inv))
        mae = mean_absolute_error(y_test_inv, predictions_inv)
        mape = mean_absolute_percentage_error(y_test_inv, predictions_inv)
        
        return {
            'RMSE': rmse,
            'MAE': mae,
            'MAPE': mape,
            'y_true': y_test_inv.flatten(),
            'y_pred': predictions_inv.flatten()
        }

    def predict_next_day(self, last_sequence):
        """
        Predicts the next day's price.
        last_sequence shape: (1, look_back, num_features)
        """
        prediction = self.model.predict(last_sequence)
        prediction_inv = self.target_scaler.inverse_transform(prediction)
        return prediction_inv[0][0]
