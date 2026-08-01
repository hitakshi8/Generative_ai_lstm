import re
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense
from tensorflow.keras.callbacks import EarlyStopping

# -----------------------------
# Load Dataset
# -----------------------------
with open("dataset.txt", "r", encoding="utf-8") as f:
    text = f.read().lower()

text = re.sub(r"[^a-z\s]", " ", text)
text = re.sub(r"\s+", " ", text).strip()

print("Dataset Loaded")

# -----------------------------
# Tokenization
# -----------------------------
tokenizer = Tokenizer()
tokenizer.fit_on_texts([text])

sequence = tokenizer.texts_to_sequences([text])[0]
vocab_size = len(tokenizer.word_index) + 1

print("Vocabulary Size:", vocab_size)

# -----------------------------
# Fixed Window
# -----------------------------
SEQ_LEN = 20

X = []
y = []

for i in range(SEQ_LEN, len(sequence)):
    X.append(sequence[i-SEQ_LEN:i])
    y.append(sequence[i])

X = np.array(X, dtype=np.int32)
y = np.array(y, dtype=np.int32)

print("X Shape:", X.shape)
print("y Shape:", y.shape)

# -----------------------------
# Model
# -----------------------------
model = Sequential([
    Embedding(input_dim=vocab_size, output_dim=100),
    LSTM(128),
    Dense(vocab_size, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

early_stop = EarlyStopping(
    monitor="loss",
    patience=2,
    restore_best_weights=True
)

# -----------------------------
# Train
# -----------------------------
model.fit(
    X,
    y,
    epochs=5,
    batch_size=256,
    callbacks=[early_stop],
    verbose=1
)

model.save("model.keras")
print("Model Saved")

# -----------------------------
# Text Generation
# -----------------------------
def generate_text(seed_text, next_words=30):
    for _ in range(next_words):
        token_list = tokenizer.texts_to_sequences([seed_text])[0]
        token_list = pad_sequences([token_list], maxlen=SEQ_LEN, padding="pre")

        predicted = np.argmax(model.predict(token_list, verbose=0), axis=-1)[0]

        output_word = ""
        for word, index in tokenizer.word_index.items():
            if index == predicted:
                output_word = word
                break

        seed_text += " " + output_word

    return seed_text

seed = "the king"

generated = generate_text(seed, 30)

print("\nGenerated Text:\n")
print(generated)

with open("output.txt", "w", encoding="utf-8") as f:
    f.write(generated)

print("Generated text saved to output.txt")
