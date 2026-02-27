# PyTorch Iris Classifier (Colab Notebook)

A beginner-friendly **PyTorch feed-forward neural network** trained on the classic **Iris dataset** to classify flowers into 3 classes:

- `0 = Setosa`
- `1 = Versicolor`
- `2 = Virginica`

This notebook demonstrates the full workflow:
**define a model → load data → preprocess → train → plot loss → evaluate → run inference → save/load model**.

---

## What’s inside

### 1) Imports
Uses:
- `torch`, `torch.nn`, `torch.nn.functional`
- `pandas` for loading + editing the dataset
- `matplotlib` for plotting training loss
- `sklearn.model_selection.train_test_split` for splitting data

---

### 2) Neural Network Model (`Model`)
A small MLP with:
- Input: **4 features** (sepal/petal length/width)
- Hidden layers: **8 neurons → 9 neurons**
- Output: **3 logits** (one per class)

Architecture:
- `Linear(4 → 8)` + ReLU  
- `Linear(8 → 9)` + ReLU  
- `Linear(9 → 3)` (raw logits)

> Note: No softmax in the model — `CrossEntropyLoss` expects raw logits.

---

### 3) Dataset
Loads Iris CSV from a public URL.

Columns:
- `sepal.length`
- `sepal.width`
- `petal.length`
- `petal.width`
- `variety` (flower label)

---

### 4) Label encoding
The notebook converts string labels into numeric classes:
- `Setosa → 0`
- `Versicolor → 1`
- `Virginica → 2`

> Tip: The notebook also includes an additional mapping step later for `y_train/y_test`.
If you already convert `my_df["variety"]` to numbers, you can simplify/remove the extra mapping step.

---

### 5) Train/test split + tensors
- Split: `test_size=0.2`, `random_state=41`
- Convert:
  - `X_train, X_test` → `torch.FloatTensor`
  - `y_train, y_test` → `torch.LongTensor` (required by `CrossEntropyLoss`)

---

### 6) Training
- Loss: `nn.CrossEntropyLoss()`
- Optimizer: `Adam(lr=0.01)`
- Trains for `100` epochs
- Tracks loss and prints progress every 10 epochs

---

### 7) Loss plot
Plots training loss vs epochs using Matplotlib.

---

### 8) Evaluation
- Disables gradients with `torch.no_grad()`
- Computes test loss
- Prints per-sample predictions and counts correct predictions

---

### 9) Inference on new samples
Runs predictions on new measurements, e.g.:
- `torch.tensor([4.7, 3.2, 1.3, 0.2])`
- `torch.tensor([5.9, 3.0, 5.1, 1.8])`

To get predicted class:
```python
pred_class = model(sample).argmax().item()
