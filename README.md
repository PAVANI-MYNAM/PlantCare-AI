# 🌿 PlantCare AI – Plant Disease Detection & Advisory System

An AI-powered plant disease detection system that combines **MobileNetV2, Grad-CAM, and Retrieval-Augmented Generation (RAG)** to identify plant diseases, explain predictions, and provide disease-specific agricultural recommendations.

## 🚀 Key Features

- **Disease Classification:** Detects 15 plant disease and healthy-leaf categories using MobileNetV2 transfer learning.
- **Model Explainability:** Uses Grad-CAM heatmaps to highlight image regions influencing predictions.
- **RAG-Based Advisory:** Retrieves relevant disease information from a structured knowledge base using Pinecone.
- **AI-Powered Recommendations:** Uses Groq LLM to generate context-grounded plant care suggestions.
- **Web Application:** Flask-based interface for uploading leaf images and viewing predictions and recommendations.

## 🏗️ System Architecture

![PlantCare AI Architecture](assets/plantcare_architecture.png)
## 📊 Dataset

- **Dataset:** PlantVillage
- **Total unique images:** 20,564
- **Number of classes:** 15
- **Duplicate removal:** 14 duplicate images removed using SHA-256 hashing.

| Dataset Split | Images |
|---|---:|
| Training | 14,394 |
| Validation | 3,085 |
| Testing | 3,085 |
| **Total** | **20,564** |

## 🧠 Model Development

- MobileNetV2 with ImageNet pretrained weights.
- Transfer learning followed by fine-tuning.
- Image resizing to 224 × 224 pixels.
- Dropout regularization and class weighting.
- Grad-CAM using the `out_relu` layer.
- Stratified 5-Fold Cross-Validation for performance consistency evaluation.

## 📈 Model Evaluation

### Independent Test Set Results

| Metric | Score |
|---|---:|
| Accuracy | **90.60%** |
| Macro F1-score | **89.91%** |
| Weighted F1-score | **90.55%** |
| Test Loss | **0.3013** |

### 5-Fold Stratified Cross-Validation

| Metric | Mean ± Standard Deviation |
|---|---:|
| Accuracy | 90.25% ± 0.39% |
| Macro Precision | 88.93% ± 1.13% |
| Macro Recall | 90.18% ± 0.68% |
| Macro F1-score | 89.18% ± 0.64% |
| Weighted F1-score | 90.20% ± 0.34% |

The independent test set was kept separate from the cross-validation process.

### Cross-Validation Performance

![Stratified K-Fold Performance](reports/stratified_kfold_performance.png)

## 🖥️ Application Screenshots

### 1. Home Page
![PlantCare AI Home Page](assets/homepage.png)

### 2. Disease Detection Result
![Disease Detection Result](assets/disease_detection.png)

### 3. Grad-CAM Explainability
![Grad-CAM Visualization](assets/gradcam_explanation.png)

### 4. AI-Powered Disease Advisory
![AI Disease Advisory](assets/disease_advisory.png)

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Deep Learning | TensorFlow, Keras, MobileNetV2 |
| Image Explainability | Grad-CAM |
| Data Processing | NumPy, Pandas, OpenCV, Scikit-learn |
| Embeddings | Sentence Transformers |
| Vector Database | Pinecone |
| Generative AI | Groq LLM |
| Backend | Flask |
| Visualization | Matplotlib |

## 📂 Project Structure

```text
plant_disease_detection/
│
├── app/
│   ├── routes.py
│   ├── templates/
│   └── static/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── knowledge_base/
│   └── disease_information.json
│
├── models/
│   └── plantcare_mobilenetv2.h5
│
├── reports/
│   ├── classification_report.csv
│   ├── confusion_matrix.png
│   ├── evaluation_metrics.json
│   ├── stratified_kfold_results.csv
│   ├── stratified_kfold_summary.json
│   └── stratified_kfold_performance.png
│
├── src/
│   ├── data_pipeline.py
│   ├── model_pipeline.py
│   ├── explainability.py
│   ├── pinecone_store.py
│   ├── rag_pipeline.py
│   ├── groq_advisor.py
│   └── video_processor.py
│
├── config.py
├── run.py
├── requirements.txt
└── README.md
```

## ⚙️ Installation & Execution

**1. Clone the repository**

```bash
git clone  https://github.com/PAVANI-MYNAM/PlantCare-AI    
cd plant_disease_detection
```

**2. Create and activate a virtual environment**

```bash
python -m venv .venv
.venv\Scripts\activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Configure environment variables**

Create a `.env` file in the project root:

```env
PINECONE_API_KEY=your_pinecone_api_key
PINECONE_INDEX_NAME=plantcare-ai
PINECONE_NAMESPACE=plant-disease
GROQ_API_KEY=your_groq_api_key
```

**5. Ensure the trained model is available**

```text
models/plantcare_mobilenetv2.h5
```

**6. Run the Flask application**

```bash
python run.py
```

Open the local URL displayed in your terminal.

## 💡 Project Highlights

- Built an end-to-end plant disease classification and advisory pipeline.
- Applied transfer learning and fine-tuning using MobileNetV2.
- Evaluated model generalization using independent testing and 5-Fold Stratified Cross-Validation.
- Integrated visual explainability through Grad-CAM.
- Combined vector search and LLM-based generation for contextual plant disease recommendations.

## ⚠️ Disclaimer

PlantCare AI is an educational decision-support project. Its predictions and recommendations should not replace professional agricultural diagnosis.
