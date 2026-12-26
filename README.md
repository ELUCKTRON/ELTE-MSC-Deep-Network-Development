# 🧠 Deep Network Development — Course Materials

<p align="center">
  <img alt="University: ELTE" src="https://img.shields.io/badge/University-ELTE-1F4E79?style=for-the-badge">
  <img alt="Program: MSc Autonomous Systems and Intelligent Robots (EIT Digital)" src="https://img.shields.io/badge/Program-MSc%20Autonomous%20Systems%20and%20Intelligent%20Robots%20%28EIT%20Digital%29-1F4E79?style=for-the-badge">
  <img alt="Semester: 1" src="https://img.shields.io/badge/Semester-1-6A1B9A?style=for-the-badge">
  <img alt="Summaries: 23" src="https://img.shields.io/badge/Summaries-23-B26A00?style=for-the-badge">
  <img alt="Status: In progress" src="https://img.shields.io/badge/Status-In%20progress-B26A00?style=for-the-badge">
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&amp;logo=python&amp;logoColor=white">
  <img alt="NumPy" src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&amp;logo=numpy&amp;logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&amp;logo=pytorch&amp;logoColor=white">
  <img alt="Matplotlib" src="https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge">
  <img alt="Jupyter" src="https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&amp;logo=jupyter&amp;logoColor=white">
</p>

> **Lecture summaries, practice summaries, homework and exam practice for the course Deep Network Development, sorted class by class.** Made for students who take this course now, prepare for the exam, or want to learn the topic on their own.

---

## 📖 Table of Contents

- [📚 About the Course](#-about-the-course)
- [🧠 Topics Covered](#-topics-covered)
- [📅 Class by Class](#-class-by-class)
- [📂 Repository Structure](#-repository-structure)
- [🚀 Getting Started](#-getting-started)
- [🔗 External Resources](#-external-resources)
- [📜 Disclaimer](#-disclaimer)
- [🌟 Star This Repo](#-star-this-repo)

---

## 📚 About the Course

| Detail | Info |
|---|---|
| **🏫 University** | Eötvös Loránd University (ELTE), Budapest |
| **🎓 Program** | MSc Autonomous Systems and Intelligent Robots (EIT Digital) |
| **📆 Semester** | 1 |
| **📘 Lectures** | 12 summaries (PDF and Markdown) |
| **📝 Practices** | 11 summaries (PDF and Markdown) |
| **🏠 Homework** | 2 files in [`homework/`](homework) |
| **🧾 Exams** | 54 files in [`exams/`](exams) |
| **🧰 Tools** | Python, NumPy, PyTorch, Matplotlib, Jupyter |

Semester 1 course of the MSc on neural networks, from linear regression to Transformers. The lectures explain the theory and the practices build it up in Python, NumPy and PyTorch. This repo has a summary of every lecture and every exercise sheet, solved exercises, and study material for the two theory tests and the coding test.

🎯 In this course we learned how a neural network is built and trained: loss functions, gradient descent and backpropagation. We worked with networks for tables, images and text, checked them with the right metrics, and wrote the whole way from a raw text file to a tested model in PyTorch.

---

## 🧠 Topics Covered

- **Regression and classification** — linear and logistic regression, gradient descent, feature scaling
- **Overfitting and validation** — train, validation and test sets, early stopping, dropout, weight decay
- **Multilayer perceptron** — neurons, activation functions, output layers and the matching loss
- **Backpropagation** — the chain rule step by step and automatic gradients in PyTorch
- **Convolutional networks** — filters, pooling, output sizes, batch normalization, residual connections, transfer learning
- **Recurrent networks** — sequences, sequence-to-sequence models, unstable gradients in time, LSTM
- **Attention and Transformers** — self-attention, word embeddings, tokenization, encoder and decoder models
- **Unsupervised learning** — clustering, autoencoders, pre-training of large language models
- **NumPy and data preparation** — masks, broadcasting, missing values, mini-batches, Dataset and DataLoader
- **Model evaluation** — confusion matrix, precision, recall and F1, comparing models fairly

---

## 📅 Class by Class

The number of a class is also the number at the start of the file names, so every file with `01-` belongs to class 1.

| Class | Lecture | Practice |
|:---:|---|---|
| **01** | [Introduction to Machine Learning](<lectures/01-intro-to-machine-learning.pdf>) | [Python Fundamentals and the Cost of Containers](<practices/01-intro-to-machine-learning.pdf>) |
| **02** | [Linear Regression](<lectures/02-linear-regression.pdf>) | [Classes, Iterators and Generators](<practices/02-linear-regression.pdf>) |
| **03** | [Multivariate and Logistic Regression](<lectures/03-logistic-regression.pdf>) | [NumPy Arrays in One Dimension](<practices/03-logistic-regression.pdf>) |
| **04** | [Overfitting, Validation and the Artificial Neuron](<lectures/04-overfitting-and-validation.pdf>) | [NumPy Arrays in Two Dimensions](<practices/04-overfitting-and-validation.pdf>) |
| **05** | [The Multilayer Perceptron](<lectures/05-multilayer-perceptron.pdf>) | [NumPy Arrays in N Dimensions](<practices/05-multilayer-perceptron.pdf>) |
| **06** | [Backpropagation](<lectures/06-backpropagation.pdf>) | [Describing a Table](<practices/06-backpropagation.pdf>) |
| **07** | [Evaluation Metrics, Regularization and Convolutional Networks](<lectures/07-convolutional-networks.pdf>) | [A First Neural Network in PyTorch](<practices/07-convolutional-networks.pdf>) |
| **08** | [Deep CNNs, Unstable Gradients and Transfer Learning](<lectures/08-deep-cnns-and-transfer-learning.pdf>) | [Preprocessing a Table and Mini-batch Iteration](<practices/08-deep-cnns-and-transfer-learning.pdf>) |
| **09** | [Recurrent Neural Networks](<lectures/09-recurrent-networks.pdf>) | [Autograd, Regularisation and Choosing the Loss in PyTorch](<practices/09-recurrent-networks.pdf>) |
| **10** | [Attention and Self-Attention](<lectures/10-attention.pdf>) | [Multi-class Classification and Model Selection](<practices/10-attention.pdf>) |
| **11** | [Word Embeddings, Tokenization and Transformers](<lectures/11-transformers-and-word-embeddings.pdf>) | [Convolution by Hand and a CNN on Shifted Images](<practices/11-transformers-and-word-embeddings.pdf>) |
| **12** | [Unsupervised Learning](<lectures/12-unsupervised-learning.pdf>) | – |

---

## 📂 Repository Structure

Click a name to open it. ✅ is in this repository, 🔒 is not included.

<details>
<summary><b>Open the file tree</b> (69 lines)</summary>

<pre>
<b>Deep Network Development/</b>
│
├── ✅ <a href="README.md">README.md</a>
│
├── <b>lectures/</b>  <i>12 summaries (PDF + md)</i>
│   ├── ✅ <a href="lectures/01-intro-to-machine-learning.pdf">01-intro-to-machine-learning</a>  (<a href="lectures/01-intro-to-machine-learning.md">md</a>)
│   ├── ✅ <a href="lectures/02-linear-regression.pdf">02-linear-regression</a>  (<a href="lectures/02-linear-regression.md">md</a>)
│   ├── ✅ <a href="lectures/03-logistic-regression.pdf">03-logistic-regression</a>  (<a href="lectures/03-logistic-regression.md">md</a>)
│   ├── ✅ <a href="lectures/04-overfitting-and-validation.pdf">04-overfitting-and-validation</a>  (<a href="lectures/04-overfitting-and-validation.md">md</a>)
│   ├── ✅ <a href="lectures/05-multilayer-perceptron.pdf">05-multilayer-perceptron</a>  (<a href="lectures/05-multilayer-perceptron.md">md</a>)
│   ├── ✅ <a href="lectures/06-backpropagation.pdf">06-backpropagation</a>  (<a href="lectures/06-backpropagation.md">md</a>)
│   ├── ✅ <a href="lectures/07-convolutional-networks.pdf">07-convolutional-networks</a>  (<a href="lectures/07-convolutional-networks.md">md</a>)
│   ├── ✅ <a href="lectures/08-deep-cnns-and-transfer-learning.pdf">08-deep-cnns-and-transfer-learning</a>  (<a href="lectures/08-deep-cnns-and-transfer-learning.md">md</a>)
│   ├── ✅ <a href="lectures/09-recurrent-networks.pdf">09-recurrent-networks</a>  (<a href="lectures/09-recurrent-networks.md">md</a>)
│   ├── ✅ <a href="lectures/10-attention.pdf">10-attention</a>  (<a href="lectures/10-attention.md">md</a>)
│   ├── ✅ <a href="lectures/11-transformers-and-word-embeddings.pdf">11-transformers-and-word-embeddings</a>  (<a href="lectures/11-transformers-and-word-embeddings.md">md</a>)
│   └── ✅ <a href="lectures/12-unsupervised-learning.pdf">12-unsupervised-learning</a>  (<a href="lectures/12-unsupervised-learning.md">md</a>)
│
├── <b>practices/</b>  <i>11 summaries (PDF + md) + code</i>
│   ├── ✅ <a href="practices/01-intro-to-machine-learning.pdf">01-intro-to-machine-learning</a>  (<a href="practices/01-intro-to-machine-learning.md">md</a>)
│   ├── ✅ <a href="practices/01-intro-to-machine-learning-leetcode-richest-customer-wealth.py">01-intro-to-machine-learning-leetcode-richest-customer-wealth.py</a>
│   ├── ✅ <a href="practices/01-intro-to-machine-learning-review-weeks-1-2.ipynb">01-intro-to-machine-learning-review-weeks-1-2.ipynb</a>
│   ├── ✅ <a href="practices/01-intro-to-machine-learning-worksheet-solution.ipynb">01-intro-to-machine-learning-worksheet-solution.ipynb</a>
│   ├── ✅ <a href="practices/02-linear-regression.pdf">02-linear-regression</a>  (<a href="practices/02-linear-regression.md">md</a>)
│   ├── ✅ <a href="practices/02-linear-regression-leetcode-design-parking-system.py">02-linear-regression-leetcode-design-parking-system.py</a>
│   ├── ✅ <a href="practices/02-linear-regression-leetcode-min-stack.py">02-linear-regression-leetcode-min-stack.py</a>
│   ├── ✅ <a href="practices/02-linear-regression-leetcode-nested-list-iterator.py">02-linear-regression-leetcode-nested-list-iterator.py</a>
│   ├── ✅ <a href="practices/02-linear-regression-leetcode-range-sum-query.py">02-linear-regression-leetcode-range-sum-query.py</a>
│   ├── ✅ <a href="practices/02-linear-regression-leetcode-two-sum.py">02-linear-regression-leetcode-two-sum.py</a>
│   ├── ✅ <a href="practices/02-linear-regression-worksheet-solution.ipynb">02-linear-regression-worksheet-solution.ipynb</a>
│   ├── ✅ <a href="practices/03-logistic-regression.pdf">03-logistic-regression</a>  (<a href="practices/03-logistic-regression.md">md</a>)
│   ├── ✅ <a href="practices/03-logistic-regression-leetcode-kids-with-candies.py">03-logistic-regression-leetcode-kids-with-candies.py</a>
│   ├── ✅ <a href="practices/03-logistic-regression-worksheet-solution.ipynb">03-logistic-regression-worksheet-solution.ipynb</a>
│   ├── ✅ <a href="practices/04-overfitting-and-validation.pdf">04-overfitting-and-validation</a>  (<a href="practices/04-overfitting-and-validation.md">md</a>)
│   ├── ✅ <a href="practices/04-overfitting-and-validation-worksheet-solution.ipynb">04-overfitting-and-validation-worksheet-solution.ipynb</a>
│   ├── ✅ <a href="practices/05-multilayer-perceptron.pdf">05-multilayer-perceptron</a>  (<a href="practices/05-multilayer-perceptron.md">md</a>)
│   ├── ✅ <a href="practices/05-multilayer-perceptron-worksheet-solution.ipynb">05-multilayer-perceptron-worksheet-solution.ipynb</a>
│   ├── ✅ <a href="practices/06-backpropagation.pdf">06-backpropagation</a>  (<a href="practices/06-backpropagation.md">md</a>)
│   ├── ✅ <a href="practices/07-convolutional-networks.pdf">07-convolutional-networks</a>  (<a href="practices/07-convolutional-networks.md">md</a>)
│   ├── ✅ <a href="practices/07-convolutional-networks-leetcode-count-smaller-numbers.py">07-convolutional-networks-leetcode-count-smaller-numbers.py</a>
│   ├── ✅ <a href="practices/08-deep-cnns-and-transfer-learning.pdf">08-deep-cnns-and-transfer-learning</a>  (<a href="practices/08-deep-cnns-and-transfer-learning.md">md</a>)
│   ├── ✅ <a href="practices/09-recurrent-networks.pdf">09-recurrent-networks</a>  (<a href="practices/09-recurrent-networks.md">md</a>)
│   ├── ✅ <a href="practices/10-attention.pdf">10-attention</a>  (<a href="practices/10-attention.md">md</a>)
│   └── ✅ <a href="practices/11-transformers-and-word-embeddings.pdf">11-transformers-and-word-embeddings</a>  (<a href="practices/11-transformers-and-word-embeddings.md">md</a>)
│
├── <b>homework/</b>  <i>homework and projects</i>
│   ├── ✅ <a href="homework/08-deep-cnns-and-transfer-learning-student-grades">08-deep-cnns-and-transfer-learning-student-grades/</a>
│   │   └── ✅ <a href="homework/08-deep-cnns-and-transfer-learning-student-grades/dndmsc26autumn_hw1.ipynb">dndmsc26autumn_hw1.ipynb</a>
│   └── ✅ <a href="homework/08-deep-cnns-and-transfer-learning-student-grades-prep.ipynb">08-deep-cnns-and-transfer-learning-student-grades-prep.ipynb</a>
│
├── <b>exams/</b>  <i>Theory tests and coding test: summaries, answers, practice questions and exercise notebooks</i>
│   ├── ✅ <a href="exams/coding-test-2026-spring">coding-test-2026-spring/</a>  <i>11 files</i>
│   ├── ✅ <a href="exams/coding-test-exercises">coding-test-exercises/</a>  <i>23 files</i>
│   ├── ✅ <a href="exams/coding-test-prep">coding-test-prep/</a>  <i>7 files</i>
│   ├── ✅ <a href="exams/theory-test-1-2026-03-31-five-papers-unsolved.pdf">theory-test-1-2026-03-31-five-papers-unsolved.pdf</a>
│   ├── ✅ <a href="exams/theory-test-1-example-answers.pdf">theory-test-1-example-answers.pdf</a>
│   ├── ✅ <a href="exams/theory-test-1-example-questions-2026-autumn.pdf">theory-test-1-example-questions-2026-autumn.pdf</a>
│   ├── ✅ <a href="exams/theory-test-1-skim-guide.pdf">theory-test-1-skim-guide.pdf</a>
│   ├── ✅ <a href="exams/theory-test-2-2026-05-12-nine-papers-unsolved.pdf">theory-test-2-2026-05-12-nine-papers-unsolved.pdf</a>
│   ├── ✅ <a href="exams/theory-test-2-architectures-and-dimensions-study-guide.pdf">theory-test-2-architectures-and-dimensions-study-guide.pdf</a>
│   ├── ✅ <a href="exams/theory-test-2-example-answers.pdf">theory-test-2-example-answers.pdf</a>
│   ├── ✅ <a href="exams/theory-test-2-example-questions-2026-autumn.pdf">theory-test-2-example-questions-2026-autumn.pdf</a>
│   ├── ✅ <a href="exams/theory-test-2-fast-read-sheet.pdf">theory-test-2-fast-read-sheet.pdf</a>
│   ├── ✅ <a href="exams/theory-test-2-practice-quiz.html">theory-test-2-practice-quiz.html</a>
│   ├── ✅ <a href="exams/theory-test-2-summary-lectures-07-12.pdf">theory-test-2-summary-lectures-07-12.pdf</a>
│   ├── ✅ <a href="exams/theory-test-2-trainer.html">theory-test-2-trainer.html</a>
│   └── ✅ <a href="exams/theory-test-2-worked-examples-and-common-mistakes.md">theory-test-2-worked-examples-and-common-mistakes.md</a>
│
└── 🔒 university/  <i>slides and sheets from the university, not included</i>
</pre>

</details>

---

## 🚀 Getting Started

```bash
pip install numpy matplotlib torch jupyter
jupyter lab exams/coding-test-exercises/01-tensors-shapes-dtypes.ipynb
```

---

## 🔗 External Resources

| Resource | What it is good for |
|---|---|
| [PyTorch tutorials](https://docs.pytorch.org/tutorials/) | official step by step guides, good for the coding test |
| [NumPy quickstart](https://numpy.org/doc/stable/user/quickstart.html) | arrays, shapes and broadcasting |
| [Dive into Deep Learning](https://d2l.ai/) | free book with code for almost every topic of the course |
| [3Blue1Brown: Neural networks](https://www.3blue1brown.com/topics/neural-networks) | videos that show gradient descent, backpropagation and attention |
| [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) | self-attention explained with pictures |

---

## 📜 Disclaimer

This repository is for learning only. It is a student project, not an official page of ELTE, and not connected to it.

- Slides, exercise sheets, official solutions and exam papers belong to the university and their authors.
- There can be mistakes. Check important things with the official course material.
- Use this material to learn, not to submit it as homework.

---

## 🌟 Star This Repo

If these materials help you, please give this repository a ⭐. It costs one click and helps other students to find it.

Found a mistake? Open an issue, every correction is welcome.

---

<p align="center">
  Made with 🧠 by <a href="https://github.com/ELUCKTRON">ELUCKTRON</a> for computer science students
</p>
