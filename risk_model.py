import numpy as np


class LogisticDefectScorer:
    def __init__(self, l2_reg: float = 0.05, lr: float = 0.1, epochs: int = 800):
        self.l2_reg = l2_reg
        self.lr = lr
        self.epochs = epochs
        self.w = None
        self.b = 0.0
        self.mean = None
        self.std = None

    @staticmethod
    def _sigmoid(z):
        z = np.clip(z, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-z))

    def fit(self, X: np.ndarray, y: np.ndarray):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.mean = X.mean(axis=0)
        self.std = np.where(X.std(axis=0) < 1e-8, 1.0, X.std(axis=0))
        Xs = (X - self.mean) / self.std

        n, d = Xs.shape
        self.w = np.zeros(d, dtype=float)
        self.b = 0.0
        for _ in range(self.epochs):
            probs = self._sigmoid(Xs @ self.w + self.b)
            err = probs - y
            grad_w = (Xs.T @ err) / n + self.l2_reg * self.w
            grad_b = float(err.mean())
            self.w -= self.lr * grad_w
            self.b -= self.lr * grad_b
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xs = (np.asarray(X, dtype=float) - self.mean) / self.std
        return self._sigmoid(Xs @ self.w + self.b)
