import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import time
np.random.seed(0)
torch.manual_seed(0)
print("=" * 65)
print("TRANSFORMERS VS RNNs")
print("=" * 65)
sequence_length = 6
number_of_samples = 2000
sequences = []
labels = []
for i in range(number_of_samples // 2):
    sequence = np.sort(
        np.random.randint(0, 10, sequence_length)
    )
    sequences.append(sequence)
    labels.append(1)
for i in range(number_of_samples // 2):
    while True:
        sequence = np.random.randint(0, 10, sequence_length)

        if not np.all(sequence[:-1] <= sequence[1:]):
            break

    sequences.append(sequence)
    labels.append(0)
X = np.array(sequences)
y = np.array(labels)
indices = np.random.permutation(number_of_samples)

X = X[indices]
y = y[indices]

X = torch.tensor(X, dtype=torch.long)
y = torch.tensor(y, dtype=torch.long)

split = int(0.8 * number_of_samples)
X_train = X[:split]
X_test = X[split:]
y_train = y[:split]
y_test = y[split:]
print("\nDataset Shape:", X.shape)
print("Training Samples:", len(X_train))
print("Testing Samples:", len(X_test))
train_dataset = TensorDataset(X_train, y_train)
train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True
)
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)
print("Device:", device)
class LSTMModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(10, 16)
        self.lstm = nn.LSTM(
            input_size=16,
            hidden_size=32,
            batch_first=True
        )
        self.fc = nn.Linear(32, 2)
    def forward(self, x):
        x = self.embedding(x)
        output, (hidden, cell) = self.lstm(x)
        output = hidden[-1]
        return self.fc(output)
class TransformerModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.embedding = nn.Embedding(10, 16)

        self.position_embedding = nn.Embedding(6, 16)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=16,
            nhead=2,
            dim_feedforward=32,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=2
        )

        self.fc = nn.Linear(16, 2)

    def forward(self, x):

        positions = torch.arange(
            6, device=x.device
        ).unsqueeze(0)

        x = self.embedding(x) + self.position_embedding(positions)

        output = self.transformer(x)
        output = output.mean(dim=1)

        return self.fc(output)
def train_model(model, model_name):
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )
    epochs = 12
    start_time = time.time()
    for epoch in range(epochs):

        model.train()

        for batch_x, batch_y in train_loader:

            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()

            outputs = model(batch_x)

            loss = criterion(outputs, batch_y)

            loss.backward()
            optimizer.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    training_time = time.time() - start_time
    model.eval()
    with torch.no_grad():

        predictions = model(
            X_test.to(device)
        ).argmax(dim=1)

        accuracy = (
            predictions == y_test.to(device)
        ).float().mean().item()

    print(f"\n{model_name} Results")
    print("Accuracy:", round(accuracy, 4))
    print("Training Time:", round(training_time, 4), "seconds")

    return accuracy, training_time
print("\n" + "=" * 65)
print("MODEL TRAINING")
print("=" * 65)
lstm_model = LSTMModel()
lstm_accuracy, lstm_time = train_model(
    lstm_model,
    "LSTM"
)
transformer_model = TransformerModel()
transformer_accuracy, transformer_time = train_model(
    transformer_model,
    "TRANSFORMER ENCODER (2 LAYERS)"
)
print("\n" + "=" * 65)
print("LSTM VS TRANSFORMER COMPARISON")
print("=" * 65)
print(
    f"{'Model':<30} {'Accuracy':<15} {'Training Time':<15}"
)
print("-" * 65)
print(
    f"{'LSTM':<30} "
    f"{lstm_accuracy:<15.4f} "
    f"{lstm_time:<15.4f}"
)
print(
    f"{'Transformer':<30} "
    f"{transformer_accuracy:<15.4f} "
    f"{transformer_time:<15.4f}"
)
print("\n" + "=" * 65)
print("WHY TRANSFORMERS REPLACED RNNs")
print("=" * 65)
print("1. Parallelism: Processes multiple tokens simultaneously.")
print("2. Long-range attention: Captures relationships between distant tokens.")
print("3. Scaling: Handles large datasets and models effectively.")
print("4. Transfer learning: Pretrained models can be adapted to many tasks.")
print("\n" + "=" * 65)
print("VANISHING GRADIENT PROBLEM")
print("=" * 65)
print("1. During backpropagation, gradients are passed through many layers.")
print("2. Gradients can become extremely small as they move backwards.")
print("3. Earlier layers receive very little information to update their weights.")
print("4. As a result, the model struggles to learn long-term dependencies.")
print("\n" + "=" * 65)
print("HOW CHATGPT-STYLE MODELS GENERATE TEXT")
print("=" * 65)

explanation = """
ChatGPT-style models generate responses by predicting one piece of
text at a time. These pieces are called tokens, and a token can be a
word, part of a word, or punctuation. First, the model receives the
prompt and converts it into tokens. It examines the prompt and the
tokens generated to understand the context. Based on patterns learned
from training text, it calculates which next token is most likely to
fit. It selects a token and adds it to the response. Then it repeats
the process, using the expanded response as context. This continues
until the model reaches a stopping point or a response-length limit.
The model does not plan the entire answer in advance; it builds the
answer step by step. This approach helps it produce explanations,
summaries, and conversations that respond to the prompt. Its output
is generated from learned statistical patterns, so it can still
make mistakes.
"""
print(explanation)
print("Word Count:", len(explanation.split()))
print("\n" + "=" * 65)
print("BONUS: KV CACHING")
print("=" * 65)
print("KV caching stores previously calculated Key and Value vectors.")
print("The model reuses them when generating the next token.")
print("It avoids recalculating attention information for earlier tokens.")
print("This reduces computation and speeds up text generation.")