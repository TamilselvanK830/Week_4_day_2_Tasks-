import numpy as np
import torch
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModel
np.random.seed(0)
print("=" * 60)
print("MULTI-HEAD ATTENTION FROM SCRATCH")
print("=" * 60)
X = np.random.rand(3, 4)
Wq = np.random.rand(4, 4)
Wk = np.random.rand(4, 4)
Wv = np.random.rand(4, 4)
Wo = np.random.rand(4, 4)
Q = X @ Wq
K = X @ Wk
V = X @ Wv
num_heads = 2
head_dim = 2
head_outputs = []
for i in range(num_heads):
    start = i * head_dim
    end = start + head_dim
    Q_head = Q[:, start:end]
    K_head = K[:, start:end]
    V_head = V[:, start:end]
    scores = Q_head @ K_head.T / np.sqrt(head_dim)
    exp_scores = np.exp(
        scores - np.max(scores, axis=1, keepdims=True)
    )
    weights = exp_scores / np.sum(
        exp_scores, axis=1, keepdims=True
    )
    head_output = weights @ V_head
    head_outputs.append(head_output)
    print(f"\nHead {i + 1} Attention Weights:")
    print(weights)
    print(f"\nHead {i + 1} Output:")
    print(head_output)
concatenated = np.concatenate(head_outputs, axis=1)
print("\nConcatenated Head Output:")
print(concatenated)
final_output = concatenated @ Wo
print("\nFinal Output After Projection:")
print(final_output)
print("\n" + "=" * 60)
print("HUGGING FACE ATTENTION INSPECTION")
print("=" * 60)
sentence = "The bank by the river was steep"
model_name = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(
    model_name,
    attn_implementation="eager"
)
model.eval()
inputs = tokenizer(sentence, return_tensors="pt")
tokens = tokenizer.convert_ids_to_tokens(
    inputs["input_ids"][0]
)
print("\nTokens:")
print(tokens)
with torch.no_grad():
    outputs = model(
        **inputs,
        output_attentions=True
    )
attention = outputs.attentions[-1]
head_attention = attention[0, 0].numpy()
bank_index = tokens.index("bank")
print("\nAttention of one head for the word 'bank':")
print("Query Token: bank")
for token, score in zip(tokens, head_attention[bank_index]):
    print(f"{token:15s} : {score:.4f}")
plt.figure(figsize=(10, 7))
plt.imshow(head_attention, cmap="viridis")
plt.xticks(range(len(tokens)), tokens, rotation=45)
plt.yticks(range(len(tokens)), tokens)
plt.xlabel("Key Tokens")
plt.ylabel("Query Tokens")
plt.title("BERT Attention Heatmap - Head 1")
plt.colorbar(label="Attention Weight")
plt.tight_layout()
plt.savefig("attention_heatmap.png")
plt.show()
print("\n" + "=" * 60)
print("WHY ARE MULTIPLE HEADS BETTER THAN ONE?")
print("=" * 60)
print("1. Different heads can focus on different parts of a sentence.")
print("2. One head can learn grammar while another learns relationships.")
print("3. Multiple heads capture different types of information.")
print("4. Combining heads gives a richer representation of the input.")
print("\nWHAT DOES THE DECODER MASK DO?")
print("=" * 60)
print("The causal mask prevents a token from looking at future tokens.")
print("It allows each token to attend only to previous and current tokens.")
print("This ensures that the model generates text in the correct order.")
print("It prevents the decoder from accessing answers from future positions.")