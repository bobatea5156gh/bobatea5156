import numpy as np
import matplotlib.pyplot as plt
import onnxruntime
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.optim as optim


class TorchNet(nn.Module):

    def __init__(self, input_dim, output_dim):
        super().__init__()

        self.fc1 = nn.Linear(input_dim, 4)
        self.fc2 = nn.Linear(4, 3)
        self.fc3 = nn.Linear(3, output_dim)

        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):

        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.sigmoid(self.fc3(x))

        return x

    def fit(self, X, y, epochs=1000, lr=0.01):

        self.train()

        criterion = nn.BCELoss()
        optimizer = optim.Adam(self.parameters(), lr=lr)

        self.loss_history = []

        for epoch in range(epochs):

            optimizer.zero_grad()

            y_pred = self.forward(X)

            loss = criterion(y_pred, y)

            loss.backward()

            optimizer.step()

            self.loss_history.append(loss.item())

            if (epoch + 1) % 100 == 0:
                print(f"Epoch {epoch + 1}/{epochs}, Loss: {loss.item():.4f}")

        return self.loss_history

    def save_onnx(self, filename, input_dim):

        self.eval()

        dummy_input = torch.randn(1, input_dim)

        torch.onnx.export(
            self,
            dummy_input,
            filename,
            export_params=True,
            opset_version=17,
            input_names=["input"],
            output_names=["output"],
            dynamo=False
        )

        print("Model saved successfully:", filename)
    def standardize(self, X):

        self.scaler = StandardScaler()

        X_scaled = self.scaler.fit_transform(X)

        return X_scaled

    def plot_loss(self):

        plt.figure(figsize=(8, 5))

        plt.plot(range(1, len(self.loss_history) + 1),
                 self.loss_history,
                 color="blue",
                 label="Training Loss")

        plt.xlabel("Epochs")
        plt.ylabel("Binary Cross-Entropy Loss")
        plt.title("Neural Network Training Loss")
        plt.legend()
        plt.grid(True)
        plt.show()

    def predict_onnx(self, filename, X):

        session = onnxruntime.InferenceSession(
            filename,
            providers=["CPUExecutionProvider"]
        )

        input_name = session.get_inputs()[0].name
        output_name = session.get_outputs()[0].name

        X_scaled = self.scaler.transform(X)
        X_scaled = X_scaled.astype(np.float32)

        prediction = session.run(
            [output_name],
            {input_name: X_scaled}
        )

        probability = prediction[0]
        predicted_class = (probability >= 0.5).astype(int)

        return probability, predicted_class