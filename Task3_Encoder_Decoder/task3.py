import numpy as np
import matplotlib.pyplot as plt
from transformers import pipeline
print("=" * 90)
print("ENCODER-ONLY VS DECODER-ONLY")
print("=" * 90)
print(f"{'Feature':<20} {'Encoder-only (BERT)':<35} {'Decoder-only (GPT)':<35}")
print("-" * 90)
rows = [
    ("Architecture", "Encoder", "Decoder"),
    ("How it reads", "Reads both directions", "Reads left to right"),
    ("What it outputs", "Contextual representations", "Next-token predictions"),
    ("Best tasks", "Classification, NER, QA", "Text generation, completion"),
    ("Example models", "BERT, RoBERTa", "GPT-2, GPT-3")
]
for row in rows:
    print(f"{row[0]:<20} {row[1]:<35} {row[2]:<35}")
print("\n" + "=" * 90)
print("SINUSOIDAL POSITIONAL ENCODING")
print("=" * 90)
positions = 10
dimensions = 8
pos_encoding = np.zeros((positions, dimensions))
for pos in range(positions):
    for i in range(dimensions):
        angle = pos / (10000 ** (2 * (i // 2) / dimensions))
        if i % 2 == 0:
            pos_encoding[pos, i] = np.sin(angle)
        else:
            pos_encoding[pos, i] = np.cos(angle)
print("\nPositional Encoding Matrix:")
print(pos_encoding)
print("\nMatrix Shape:", pos_encoding.shape)
plt.figure(figsize=(10, 6))
plt.imshow(pos_encoding, cmap="viridis", aspect="auto")
plt.xlabel("Embedding Dimensions")
plt.ylabel("Token Positions")
plt.title("Sinusoidal Positional Encoding Heatmap")
plt.xticks(range(dimensions))
plt.yticks(range(positions))
plt.colorbar(label="Encoding Value")
plt.tight_layout()
plt.savefig("positional_encoding_heatmap.png")
plt.show()
print("\n" + "=" * 90)
print("WHY IS POSITIONAL ENCODING IMPORTANT?")
print("=" * 90)
print("1. Without positional encoding, the model cannot identify word positions.")
print("2. It cannot easily distinguish different word orders in a sentence.")
print("3. Word relationships and sentence meanings may become unclear.")
print("4. Positional encoding adds position information to token embeddings.")
print("\n" + "=" * 90)
print("BERT - FILL MASK EXAMPLE")
print("=" * 90)
fill_mask = pipeline(
    "fill-mask",
    model="google-bert/bert-base-uncased"
)
sentence = "The capital of France is [MASK]."
print("\nInput Sentence:", sentence)
print("\nBERT Predictions:")
results = fill_mask(sentence, top_k=3)
for result in results:
    print(
        result["token_str"],
        "->",
        round(result["score"], 4)
    )
print("\n" + "=" * 90)
print("GPT-2 - TEXT GENERATION EXAMPLE")
print("=" * 90)
generator = pipeline(
    "text-generation",
    model="openai-community/gpt2"
)
prompt = "Artificial intelligence is"
print("\nInput Prompt:", prompt)
print("\nGPT-2 Generated Text:")
generated = generator(
    prompt,
    max_new_tokens=30,
    num_return_sequences=1,
    do_sample=False,
    pad_token_id=50256
)
print(generated[0]["generated_text"])