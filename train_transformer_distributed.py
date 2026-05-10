from pyspark.sql import SparkSession
from pyspark.ml.torch.distributor import TorchDistributor

spark = SparkSession.builder \
    .appName("DistributedTransformerTrain") \
    .getOrCreate()


def train():
    import re
    import pandas as pd
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader

    DEVICE = torch.device("cpu")

    CSV_PATH = "/home/guest/shenhaiqiang/transformer_train.csv"
    MODEL_PATH = "/home/guest/shenhaiqiang/transformer_news.pt"

    MAX_LEN = 64
    BATCH_SIZE = 8
    EPOCHS = 2
    MAX_VOCAB = 30000

    print("Loading CSV...")
    df = pd.read_csv(CSV_PATH).dropna()
    df = df.head(5000)

    texts = df["full_text"].astype(str).tolist()
    labels_raw = df["topic"].astype(str).tolist()

    labels_sorted = sorted(list(set(labels_raw)))
    label_to_id = {label: i for i, label in enumerate(labels_sorted)}
    y = [label_to_id[x] for x in labels_raw]

    num_classes = len(labels_sorted)

    print("Classes:", num_classes)
    print("Labels:", labels_sorted)

    def tokenize(text):
        return re.findall(r"[а-яa-z0-9]+", text.lower())

    print("Building vocabulary...")

    freq = {}

    for text in texts:
        for token in tokenize(text):
            freq[token] = freq.get(token, 0) + 1

    most_common = sorted(freq.items(), key=lambda x: x[1], reverse=True)[:MAX_VOCAB - 2]

    word_to_id = {
        "<PAD>": 0,
        "<UNK>": 1
    }

    for word, _ in most_common:
        word_to_id[word] = len(word_to_id)

    vocab_size = len(word_to_id)

    print("Vocab size:", vocab_size)

    def encode(text):
        tokens = tokenize(text)
        ids = [word_to_id.get(t, 1) for t in tokens[:MAX_LEN]]

        if len(ids) < MAX_LEN:
            ids += [0] * (MAX_LEN - len(ids))

        return ids

    encoded = [encode(t) for t in texts]

    split = int(len(encoded) * 0.8)

    train_x = encoded[:split]
    train_y = y[:split]

    test_x = encoded[split:]
    test_y = y[split:]

    class NewsDataset(Dataset):
        def __init__(self, xs, ys):
            self.xs = xs
            self.ys = ys

        def __len__(self):
            return len(self.xs)

        def __getitem__(self, idx):
            return {
                "input_ids": torch.tensor(self.xs[idx], dtype=torch.long),
                "label": torch.tensor(self.ys[idx], dtype=torch.long)
            }

    train_loader = DataLoader(
        NewsDataset(train_x, train_y),
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    test_loader = DataLoader(
        NewsDataset(test_x, test_y),
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    class SmallTransformer(nn.Module):
        def __init__(self, vocab_size, embed_dim, num_heads, hidden_dim, num_classes):
            super().__init__()

            self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)

            encoder_layer = nn.TransformerEncoderLayer(
                d_model=embed_dim,
                nhead=num_heads,
                dim_feedforward=hidden_dim,
                batch_first=True
            )

            self.transformer = nn.TransformerEncoder(
                encoder_layer,
                num_layers=2
            )

            self.fc = nn.Linear(embed_dim, num_classes)

        def forward(self, input_ids):
            x = self.embedding(input_ids)
            x = self.transformer(x)
            x = x.mean(dim=1)
            return self.fc(x)

    model = SmallTransformer(
        vocab_size=vocab_size,
        embed_dim=64,
        num_heads=4,
        hidden_dim=128,
        num_classes=num_classes
    ).to(DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    criterion = nn.CrossEntropyLoss()

    print("Training started...")

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0

        for batch in train_loader:
            input_ids = batch["input_ids"].to(DEVICE)
            labels = batch["label"].to(DEVICE)

            optimizer.zero_grad()
            outputs = model(input_ids)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch + 1} Loss: {total_loss:.4f}")

    print("Evaluating...")

    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(DEVICE)
            labels = batch["label"].to(DEVICE)

            outputs = model(input_ids)
            preds = outputs.argmax(dim=1)

            correct += (preds == labels).sum().item()
            total += labels.size(0)

    accuracy = correct / total if total > 0 else 0.0

    print("Accuracy:", accuracy)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "labels": labels_sorted,
            "word_to_id": word_to_id,
            "vocab_size": vocab_size,
            "embed_dim": 64,
            "num_heads": 4,
            "hidden_dim": 128,
            "num_classes": num_classes,
            "max_len": MAX_LEN
        },
        MODEL_PATH
    )

    print("Model saved to:", MODEL_PATH)

    return "Transformer training completed"


distributor = TorchDistributor(
    num_processes=1,
    local_mode=True,
    use_gpu=False
)

result = distributor.run(train)

print(result)

spark.stop()
