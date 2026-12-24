# CineAI – Mood-Based Movie Recommendation System

## Project Overview

CineAI is a machine learning-based movie recommendation system that recommends movies according to users' moods, interests, goals, and viewing preferences.

The system combines machine learning models, content-based filtering, clustering, and personalized recommendation techniques to provide relevant movie suggestions through an interactive Streamlit application.

## Main Features

- **Movie-Based Recommendations:** Find similar movies based on a selected movie.
- **Mood-Based Recommendations:** Get recommendations for six moods: Happy, Sad, Relaxed, Excited, Romantic, and Motivated.
- **Hybrid AI Recommendations:** Combines content similarity, mood predictions, popularity predictions, clustering, and personal preferences.
- **Personal AI:** Uses watch history, likes, dislikes, favorites, and ratings to personalize recommendations.
- **Goal-Based Recommendations:** Suggests movies according to users' goals and intentions.
- **Trending Movies:** Displays movies ranked using predicted popularity.
- **AI Chatbot:** Helps users discover movies through natural-language keyword-based queries.
- **User Analytics:** Visualizes mood distribution, genre preferences, watch history, ratings, likes, and favorites.

## Machine Learning Components

### 1. Mood Classification

- Random Forest classification.
- Artificial Neural Network (ANN) classification.
- Six movie mood categories.
- Mood prediction probabilities used in recommendations.

### 2. Popularity Prediction

- Linear Regression.
- Decision Tree Regression.
- Random Forest Regression.
- RandomizedSearchCV for hyperparameter tuning.
- Evaluation using MAE, RMSE, and R².

### 3. Movie Clustering

- K-Means clustering.
- TF-IDF text features.
- Genre and numerical features.
- Truncated SVD for dimensionality reduction.

### 4. Recommendation Techniques

- TF-IDF and cosine similarity.
- Mood-based recommendation scoring.
- Popularity-based ranking.
- Hybrid recommendation scoring.
- Personalized recommendations using user activity.

## Project Structure

```text
AI_Movie_Recommendation/
│
├── app.py
├── analytics.py
├── chatbot.py
├── ml_model.py
├── mood_detector.py
├── recommendation_engine.py
├── user_system.py
├── utils.py
│
├── assets/
│
├── dataset/
│   ├── tmdb_5000_movies.csv
│   ├── tmdb_5000_credits.csv
│   ├── processed_movies.csv
│   ├── feature_engineered_movies.csv
│   ├── mood_annotation_batch.csv
│   ├── mood_annotation_template.csv
│   ├── movie_mood_predictions.csv
│   ├── movie_mood_ann_predictions.csv
│   ├── movie_popularity_predictions.csv
│   └── movie_clusters.csv
│
├── models/
│   ├── mood_classifier.joblib
│   ├── mood_ann_classifier.joblib
│   ├── popularity_regressor.joblib
│   └── movie_kmeans.joblib
│
├── notebooks/
│   ├── 01_Data_Preprocessing.ipynb
│   ├── 02_Exploratory_Data_Analysis.ipynb
│   ├── 03_Feature_Engineering.ipynb
│   ├── 04_Mood_Classification.ipynb
│   ├── 05_Popularity_Prediction.ipynb
│   ├── 06_KMeans_Clustering.ipynb
│   └── 07_Artificial_Neural_Network.ipynb
│
├── requirements.txt
└── README.md
```

## Dataset

CineAI uses the TMDB 5000 Movies and Credits datasets.

The dataset contains movie information such as titles, genres, overviews, keywords, popularity, ratings, and cast and crew information.

The project also includes manually annotated mood data used for mood classification.

Additional processed and feature-engineered datasets are included to support the machine learning models and recommendation engine.

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/ManahilTanveer/CineAI-Movie-Recommendation-System.git
```

### 2. Navigate to the Project Directory

```bash
cd CineAI-Movie-Recommendation-System
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

## Running the Application

Start the CineAI application using:

```bash
streamlit run app.py
```

The application will open in your browser.

## Running the Notebooks

Open the project folder in VS Code or Jupyter Notebook.

Install the dependencies and select the project's Python environment as the notebook kernel.

Run the seven notebooks in numerical order, beginning with data preprocessing and ending with ANN mood classification.

**Note:** The project already includes trained model files and processed datasets. Running all notebooks again may regenerate these artifacts.

## Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib
- Jupyter Notebook

## Project Objective

The objective of CineAI is to demonstrate how machine learning and recommendation techniques can improve movie discovery through mood-aware, goal-based, and personalized recommendations

---

**Project:** CineAI – Mood-Based Movie Recommendation System  
**Degree Program:** BS Computer Science  
**Semester:** 6th Semester

---

## Copyright Notice

Copyright © 2026 Manahil Tanveer, Muhammad Ayaan Khan, and Marium Kashif. All rights reserved.

This repository contains original project code, documentation, notebooks, and other materials developed collaboratively for **CineAI – Mood-Based Movie Recommendation System**.

This repository is publicly available for viewing and academic evaluation and is not released under an open-source license. Except for the permissions granted under GitHub's Terms of Service to view and fork public repositories through GitHub, no permission is granted to reproduce, redistribute, modify, or use the original project materials without prior written permission from the respective copyright owners, except where permitted by applicable law.

Third-party libraries, datasets, media, and other externally sourced materials remain subject to their respective owners' copyrights and licenses.

**Project Repository:** https://github.com/ManahilTanveer/CineAI-Movie-Recommendation-System


