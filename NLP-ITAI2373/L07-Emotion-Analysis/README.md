# 🧠 L07 – Sentiment & Emotion Analysis in the Real World

**Course:** ITAI 2373 – Natural Language Processing  
**Student:** Sharise Griggs  
**Assignment:** Lab 07 – Multimodal Emotion Detection  
**Grade Received:** ✅ 91 / 100  

---

## 📖 Project Overview

This lab challenged me to go beyond simple polarity detection and build a real-world, **multi-layered emotion analysis pipeline** — including both **text** and **audio inputs**.

From rule-based sentiment analysis to machine learning models and ethical evaluation, I designed and tested systems that interpret not just what people say… but how they feel.

---

## 🧠 Key Features

| Component                | Method Used |
|--------------------------|-------------|
| Rule-Based Sentiment     | VADER & TextBlob |
| Machine Learning Models  | Logistic Regression, Random Forest |
| Audio Emotion Detection  | Librosa Feature Extraction |
| Multimodal Analysis      | Text + Speech combo |
| Reflection & Ethics      | Bias, culture, emotional nuance |

---

## 🧪 Code Breakdown

### Part 1: Text Sentiment with VADER vs TextBlob
- Tested on 5 custom sentences
- Observed how each tool handled sarcasm, negation, and intensity
- Compared agreement and disagreement in outputs

### Part 2: ML-Based Emotion Detection
- Used labeled emotion dataset
- Vectorized text using TF-IDF
- Trained both Logistic Regression and Random Forest
- Evaluated accuracy, confusion matrix, and feature importance

### Part 3: Audio Emotion
- Extracted MFCC and Chroma features from audio clips
- Trained classifier for detecting tone-based emotions
- Reflected on cultural bias and false positives

### Part 4: Multimodal System
- Combined predictions from both audio + text
- Discussed real-world use (e.g., mental health apps, chatbots)

---

## 📊 Results

- VADER was more sensitive to negation, but sometimes overreacted to punctuation
- TextBlob was more stable but less nuanced
- ML models showed solid accuracy, especially Random Forest on neutral text
- Audio emotion detection ran successfully (feature importance plot was noted for next time)

---

## 💡 What I Learned

- Emotion detection isn’t one-size-fits-all — **tone + context = meaning**
- Cultural background deeply affects how emotions are expressed and interpreted
- Bias in datasets = bias in models — this must be confronted head-on
- Combining speech and text creates a **richer understanding of emotional intent**

---

## 🔧 How to Run

### Requirements:
```bash
pip install nltk
pip install textblob
pip install scikit-learn
pip install librosa
