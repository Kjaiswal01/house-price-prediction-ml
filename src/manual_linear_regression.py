import numpy as np
import pandas as pd


class ManualLinearRegression:
    """Multiple Linear Regression trained from scratch using Batch Gradient Descent."""

    def __init__(self, learning_rate: float = 0.05, n_iterations: int = 1500):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.weights = None
        self.bias = 0.0
        self.loss_history = []

    def fit(self, X: np.ndarray, y: np.ndarray):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0.0
        self.loss_history = []

        for i in range(self.n_iterations):
            # 1. Forward pass: compute predictions
            y_pred = np.dot(X, self.weights) + self.bias

            # 2. Compute MSE loss
            error = y_pred - y
            mse = np.mean(error ** 2)
            self.loss_history.append(mse)

            # 3. Compute gradients (partial derivatives)
            dw = (2 / n_samples) * np.dot(X.T, error)
            db = (2 / n_samples) * np.sum(error)

            # 4. Update weights and bias downhill
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.dot(X, self.weights) + self.bias


def evaluate_manual_model():
    X_train = pd.read_csv("data/processed/X_train.csv").values
    X_test = pd.read_csv("data/processed/X_test.csv").values
    y_train = pd.read_csv("data/processed/y_train.csv").values.ravel()
    y_test = pd.read_csv("data/processed/y_test.csv").values.ravel()

    model = ManualLinearRegression(learning_rate=0.05, n_iterations=2000)
    model.fit(X_train, y_train)

    y_pred_test = model.predict(X_test)
    rmse = np.sqrt(np.mean((y_test - y_pred_test) ** 2))
    ss_res = np.sum((y_test - y_pred_test) ** 2)
    ss_tot = np.sum((y_test - np.mean(y_test)) ** 2)
    r2 = 1 - (ss_res / ss_tot)

    print(f"Initial Training MSE: {model.loss_history[0]:.2f}")
    print(f"Final Training MSE:   {model.loss_history[-1]:.2f}")
    print(f"Test RMSE:            {rmse:.2f} Lakhs")
    print(f"Test R2 Score:        {r2:.4f}")


if __name__ == "__main__":
    evaluate_manual_model()
