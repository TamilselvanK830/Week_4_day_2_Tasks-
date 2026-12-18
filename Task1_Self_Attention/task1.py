import numpy as np
np.random.seed(0)
X = np.random.rand(4, 3)
print("Token Vectors:")
print(X)
Wq = np.random.rand(3, 3)
Wk = np.random.rand(3, 3)
Wv = np.random.rand(3, 3)
Q = X @ Wq
K = X @ Wk
V = X @ Wv
d = 3
scores = Q @ K.T / np.sqrt(d)
print("\nAttention Scores:")
print(scores)
exp_scores = np.exp(
    scores - np.max(scores, axis=1, keepdims=True)
)
attention_weights = exp_scores / np.sum(
    exp_scores, axis=1, keepdims=True
)
print("\nAttention Weight Matrix (4x4):")
print(attention_weights)
output = attention_weights @ V
print("\nAttention Output:")
print(output)
print("\nRow Sums:")
print(np.sum(attention_weights, axis=1))
print("\nVerification:")
print(np.allclose(np.sum(attention_weights, axis=1), 1))
print("\nQUERY, KEY AND VALUE - LIBRARY ANALOGY")
print("=" * 55)
print("1. Query (Q): Represents what information a token is looking for,")
print("   like a person searching for a particular book in a library.")
print("2. Key (K): Represents the information used to identify each token,")
print("   like book titles and keywords in a library.")
print("3. Value (V): Contains the actual information of each token,")
print("   like the contents of the books.")
print("4. Query is compared with all Keys to find relevant tokens,")
print("   just like matching a search with book titles.")
print("5. Softmax converts scores into attention weights,")
print("   which are used to combine Values and produce the final output.")
print("\nSELF-ATTENTION DATA FLOW DIAGRAM")
print("=" * 55)
print("""
       Input Token Vectors
                |
                v
       Linear Transformations
                |
        +-------+-------+
        |       |       |
        v       v       v
      Query    Key    Value
       (Q)     (K)     (V)
        |       |
        +---+---+
            |
            v
       Q @ K.T
            |
            v
      Divide by sqrt(d)
            |
            v
         Softmax
            |
            v
    Attention Weight Matrix
            |
            v
       Weights @ V
            |
            v
    Final Attention Output
""")
