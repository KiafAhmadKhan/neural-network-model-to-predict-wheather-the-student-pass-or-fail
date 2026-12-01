<div align="center">
  <h1>🧠 Student Pass/Fail Predictor (Neural Network)</h1>
  <p>A Multi-Layer Perceptron (MLP) Neural Network model built with <b>Scikit-Learn</b> to predict whether a student will <b>Pass</b> or <b>Fail</b> an exam based on study hours and previous exam scores.</p>

  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white" />
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" />
  <img src="https://img.shields.io/badge/Model-MLP_Neural_Network-FF6F00?style=for-the-badge" />
</div>

---

## 🎯 Problem Statement

Build a neural network classification model to predict a student's exam outcome (**Pass** / **Fail**) using two input features:
- **Hours Studied**
- **Previous Exam Score**

---

## ⚙️ How It Works

1. **Data Preparation:** Combines study hours and previous exam scores into a 2D feature matrix using `np.column_stack`.
2. **Label Encoding:** Converts categorical target labels (`pass`/`fail`) into numerical values using `LabelEncoder`.
3. **Neural Network Architecture:** Trains an `MLPClassifier` with:
   - **Hidden Layer:** 1 hidden layer with 4 neurons (`hidden_layer_sizes=(4,)`)
   - **Activation Function:** Logistic / Sigmoid (`activation='logistic'`)
   - **Max Iterations:** `1000` (`random_state=42`)
4. **Prediction & Decoding:** Predicts the outcome for new student data (e.g., `2.0` study hours, `78` previous score) and decodes it back to `pass` or `fail` using `inverse_transform`.

---

## 🛠️ Tech Stack

- **Language:** Python 3
- **Libraries:** `numpy`, `pandas`, `scikit-learn` (`MLPClassifier`, `LabelEncoder`)

---

## 🚀 Installation & Usage

```bash
git clone [https://github.com/KiafAhmadKhan/neural-network-model-to-predict-wheather-the-student-pass-or-fail.git](https://github.com/KiafAhmadKhan/neural-network-model-to-predict-wheather-the-student-pass-or-fail.git)
cd neural-network-model-to-predict-wheather-the-student-pass-or-fail
pip install numpy pandas scikit-learn
python main.py

(Replace main.py with your actual .py filename.)


Example Output
Plaintext
Predicted exam outcome for new student: pass
