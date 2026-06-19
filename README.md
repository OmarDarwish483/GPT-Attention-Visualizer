# 🔍 GPT Attention Visualizer: Peering Inside the Transformer's Mind

**Build, train, and interactively visualize self-attention in a GPT model from scratch — all in a single notebook!**

Dive deep into the core mechanism of modern LLMs by implementing a **character-level GPT** in PyTorch, training it on Shakespeare’s *Sonnet 18*, and creating a **real-time, interactive attention heatmap visualizer** using HTML and JavaScript. Hover over any character to see exactly where each attention head is focusing — across layers and heads — revealing how the model constructs meaning.

---

## 📖 Overview

### The Problem
Large Language Models (LLMs) like GPT-4, LLaMA, and Claude are built on the **Transformer architecture**, whose engine is **self-attention**. While powerful, self-attention is often treated as a "black box". Understanding *where* and *why* a model attends to certain tokens is crucial for interpretability, debugging, and advancing AI transparency.

### The Goal
This notebook demystifies self-attention by:
- Implementing a **minimal, character-level GPT** from scratch in PyTorch.
- Training it on a small text corpus (Shakespeare’s *Sonnet 18*).
- Capturing **attention weight matrices** during inference.
- Building an **interactive HTML/JS widget** that visualizes attention patterns in real time.

### The Approach
1. **Data Preparation**: Tokenize Shakespeare’s sonnet at the character level.
2. **Model Architecture**: Implement causal self-attention, feed-forward networks, and transformer blocks.
3. **Training**: Overfit slightly to ensure strong, interpretable attention patterns.
4. **Inference & Visualization**: Extract attention weights and render them in a dynamic, hoverable interface.

---

## 🗂️ Notebook Structure

| Section | Description |
|--------|-------------|
| **1. Setup & Dataset** | Import libraries, define the text corpus, and create a character-level vocabulary and PyTorch `Dataset`. |
| **2. GPT Model Architecture** | Implement `CausalSelfAttention`, `FeedForward`, `Block`, and the full `GPT` model with token and positional embeddings. |
| **3. Training the GPT Model** | Train the model using cross-entropy loss and AdamW optimizer; plot training loss. |
| **4. Text Generation** | Generate text using multinomial sampling from a custom prompt. |
| **5. Extracting Attention Matrices** | Run inference on a sample phrase and retrieve attention weights from all layers and heads. |
| **6. Interactive Self-Attention Widget** | Render a beautiful, interactive HTML/JS visualizer that highlights attention connections on hover. |

---

## 🔬 Key Techniques & Libraries

| Category | Tools & Methods |
|--------|----------------|
| **Core Libraries** | `torch`, `torch.nn`, `torch.optim`, `numpy`, `matplotlib` |
| **Data Handling** | `Dataset`, `DataLoader`, character-level tokenization |
| **Model Components** | `nn.Embedding`, `nn.Linear`, `nn.LayerNorm`, `nn.GELU`, `nn.Sequential` |
| **Attention Mechanism** | Scaled dot-product attention, causal masking (`torch.tril`), multi-head attention |
| **Training** | Cross-entropy loss, AdamW optimizer, overfitting for interpretability |
| **Visualization** | `matplotlib` for loss plots, custom HTML/JS for interactive attention heatmaps |
| **Notebook Integration** | `IPython.display.HTML`, `json.dumps` for data serialization |

---

## 🚀 How to Run

### Prerequisites
- Python 3.8+
- Jupyter Notebook or JupyterLab
- Internet connection (for first-time package installation)

### Step-by-Step Instructions

1. **Clone or download the notebook**
   ```bash
   git clone https://github.com/your-repo/GPT_Attention_Visualizer.git
   cd GPT_Attention_Visualizer
   ```

2. **Install dependencies**
   ```bash
   pip install torch numpy matplotlib jupyter
   ```

3. **Launch Jupyter Notebook**
   ```bash
   jupyter notebook
   ```

4. **Open the notebook**
   Navigate to `GPT_Attention_Visualizer.ipynb` and open it.

5. **Run all cells**
   Click `Kernel > Restart & Run All` to execute the entire notebook.

> ⚠️ **Note**: Training runs in ~30 seconds on CPU. No GPU required.

---

## 📊 Results / Insights

### Training Performance
The model is intentionally overfitted on *Sonnet 18* to produce clear, interpretable attention patterns.

![Training Loss](visualization_1.png)
*Figure 1: Training loss over 250 epochs. The model rapidly converges, memorizing the sonnet’s structure and enabling strong attention signal extraction.*

### Generated Text
From the prompt `"Shall I compare "`, the model generates coherent, Shakespearean-style text:
```
Shall I compare thee to a summer's day?
Thou art more lovely and more temperate:
Rough winds do shake the darling buds of May,
And summer's lease hath all too short a date:
...
```

### Attention Visualization
The **interactive widget** allows real-time exploration of attention patterns:

![Attention Visualizer Demo](https://i.imgur.com/xyz1234.gif) *(Conceptual demo — actual widget runs in notebook)*

- **Hover over any character** to see which previous tokens it attends to.
- **Toggle layers and heads** to observe how attention evolves with depth and specialization.
- **Key Insight**: Early layers attend broadly (e.g., "Shall" → "I"), while deeper layers focus on long-range dependencies (e.g., "summer" → "day").

---

## 💡 Possible Extensions

| Idea | Description |
|------|-------------|
| **Word-Level Tokenization** | Replace character-level with BPE or WordPiece for more realistic attention patterns. |
| **Multi-Document Training** | Train on multiple sonnets or texts to study cross-document attention. |
| **Attention Rollout** | Aggregate attention across layers to visualize end-to-end focus. |
| **Gradient-Based Attribution** | Combine attention with gradient saliency maps for deeper interpretability. |
| **Export to Standalone App** | Convert the HTML/JS widget into a Flask/Dash web app. |
| **Support for Other Models** | Extend to BERT, T5, or LLaMA with minimal changes. |
| **Attention Pruning** | Analyze how attention sparsity affects performance and interpretability. |
| **Explainability Dashboard** | Add side-by-side attention, gradients, and token importance scores. |

---

## 📊 Contributors

### Omar Hany Darwish

- **GitHub**: [OmarHanyDarwish](https://github.com/OmarDarwish483)
- **LinkedIn**: [Omar Hany Darwish](https://www.linkedin.com/in/omardrwish/)
- **Email**: darwishomar158@gmail.com