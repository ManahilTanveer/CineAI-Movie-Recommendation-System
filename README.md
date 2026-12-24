\# CineAI – Mood-Based Movie Recommendation System



\## Project Overview



CineAI is a machine learning-based movie recommendation system that recommends movies according to users' moods, interests, goals, and viewing preferences.



The system combines machine learning models, content-based filtering, clustering, and personalized recommendation techniques to provide relevant movie suggestions through an interactive Streamlit application.



\## Main Features



\- \*\*Movie-Based Recommendations:\*\* Find similar movies based on a selected movie.

\- \*\*Mood-Based Recommendations:\*\* Get recommendations for six moods: Happy, Sad, Relaxed, Excited, Romantic, and Motivated.

\- \*\*Hybrid AI Recommendations:\*\* Combines content similarity, mood predictions, popularity predictions, clustering, and personal preferences.

\- \*\*Personal AI:\*\* Uses watch history, likes, dislikes, favorites, and ratings to personalize recommendations.

\- \*\*Goal-Based Recommendations:\*\* Suggests movies according to users' goals and intentions.

\- \*\*Trending Movies:\*\* Displays movies ranked using predicted popularity.

\- \*\*AI Chatbot:\*\* Helps users discover movies through natural-language keyword-based queries.

\- \*\*User Analytics:\*\* Visualizes mood distribution, genre preferences, watch history, ratings, likes, and favorites.



\## Machine Learning Components



\### 1. Mood Classification

\- Random Forest classification.

\- Artificial Neural Network (ANN) classification.

\- Six movie mood categories.

\- Mood prediction probabilities used in recommendations.



\### 2. Popularity Prediction

\- Linear Regression.

\- Decision Tree Regression.

\- Random Forest Regression.

\- RandomizedSearchCV for hyperparameter tuning.

\- Evaluation using MAE, RMSE, and R².



\### 3. Movie Clustering

\- K-Means clustering.

\- TF-IDF text features.

\- Genre and numerical features.

\- Truncated SVD for dimensionality reduction.



\### 4. Recommendation Techniques

\- TF-IDF and cosine similarity.

\- Mood-based recommendation scoring.

\- Popularity-based ranking.

\- Hybrid recommendation scoring.

\- Personalized recommendations using user activity.



\## Project Structure



```text

AI\_Movie\_Recommendation/

│

├── app.py

├── analytics.py

├── chatbot.py

├── ml\_model.py

├── mood\_detector.py

├── recommendation\_engine.py

├── user\_system.py

├── utils.py

│

├── dataset/

│   ├── tmdb\_5000\_movies.csv

│   ├── tmdb\_5000\_credits.csv

│   ├── processed\_movies.csv

│   ├── feature\_engineered\_movies.csv

│   ├── mood\_annotation\_batch.csv

│   ├── mood\_annotation\_template.csv

│   ├── movie\_mood\_predictions.csv

│   ├── movie\_mood\_ann\_predictions.csv

│   ├── movie\_popularity\_predictions.csv

│   └── movie\_clusters.csv

│

├── models/

│   ├── mood\_classifier.joblib

│   ├── mood\_ann\_classifier.joblib

│   ├── popularity\_regressor.joblib

│   └── movie\_kmeans.joblib

│

├── notebooks/

│   ├── 01\_Data\_Preprocessing.ipynb

│   ├── 02\_Exploratory\_Data\_Analysis.ipynb

│   ├── 03\_Feature\_Engineering.ipynb

│   ├── 04\_Mood\_Classification.ipynb

│   ├── 05\_Popularity\_Prediction.ipynb

│   ├── 06\_KMeans\_Clustering.ipynb

│   └── 07\_Artificial\_Neural\_Network.ipynb

│

├── requirements.txt

└── README.md

```



\## Dataset



CineAI uses the TMDB 5000 Movies and Credits datasets.



The dataset contains movie information such as titles, genres, overviews, keywords, popularity, ratings, and cast and crew information.



The project also includes manually annotated mood data used for mood classification.



\## Installation



\### 1. Clone or download the project



Download the project folder to your computer.



\### 2. Create a virtual environment



```bash

python -m venv venv

```



\### 3. Activate the environment



Windows PowerShell:



```powershell

.\\venv\\Scripts\\Activate.ps1

```



\### 4. Install dependencies



```bash

pip install -r requirements.txt

```



\## Running the Application



Start the CineAI application using:



```bash

streamlit run app.py

```



The application will open in your browser.



\## Running the Notebooks



Open the project folder in VS Code or Jupyter Notebook.



Install the dependencies and select the project's Python environment as the notebook kernel.



Run the seven notebooks in numerical order, beginning with data preprocessing and ending with ANN mood classification.



\*\*Note:\*\* The project already includes trained model files and processed datasets. Running all notebooks again may regenerate these artifacts.



\## Technologies Used



\- Python

\- Streamlit

\- Pandas

\- NumPy

\- Scikit-learn

\- Matplotlib

\- Joblib

\- Jupyter Notebook



\## Project Objective



The objective of CineAI is to demonstrate how machine learning and recommendation techniques can improve movie discovery through mood-aware, goal-based, and personalized recommendations.



\---



\*\*Project:\*\* CineAI – Mood-Based Movie Recommendation System  

\*\*Degree Program:\*\* BS Computer Science  

\*\*Semester:\*\* 6th Semester

