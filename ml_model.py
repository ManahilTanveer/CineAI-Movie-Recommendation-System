from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder
import numpy as np


class PreferenceModel:
    def __init__(self):
        self.model = GradientBoostingClassifier(n_estimators=50, random_state=42)
        self.le = LabelEncoder()
        self._trained = False

    def _extract_features(self, user_data):
        likes = len(user_data.get("likes", []))
        dislikes = len(user_data.get("dislikes", []))
        favorites = len(user_data.get("favorites", []))
        watched = len(user_data.get("watch_history", []))
        ratings = list(user_data.get("ratings", {}).values())
        avg_rating = np.mean(ratings) if ratings else 3.0
        genre_diversity = len(user_data.get("genre_counts", {}))
        mood_diversity = len(set(m["mood"] for m in user_data.get("mood_history", [])))
        return [likes, dislikes, favorites, watched, avg_rating, genre_diversity, mood_diversity]

    def train(self):
        # Synthetic training data: [likes, dislikes, favs, watched, avg_rating, genre_div, mood_div]
        X = np.array([
            [8,  1, 5, 10, 4.5, 5, 3],   # diverse_explorer
            [1,  7, 0,  2, 2.0, 1, 1],   # casual_skeptic
            [5,  2, 3,  6, 3.8, 3, 2],   # genre_loyalist
            [0,  0, 0,  0, 3.0, 0, 0],   # new_user
            [10, 0, 8, 15, 4.8, 7, 5],   # power_user
            [3,  4, 1,  4, 3.2, 2, 2],   # balanced_viewer
            [6,  1, 2,  8, 4.0, 2, 1],   # action_fan
            [2,  6, 0,  3, 2.5, 1, 3],   # picky_viewer
        ])
        y = [
            "diverse_explorer",
            "casual_skeptic",
            "genre_loyalist",
            "new_user",
            "power_user",
            "balanced_viewer",
            "genre_loyalist",
            "picky_viewer",
        ]
        self.le.fit(y)
        self.model.fit(X, self.le.transform(y))
        self._trained = True

    def predict(self, user_data):
        if not self._trained:
            self.train()
        features = np.array([self._extract_features(user_data)])
        label_idx = self.model.predict(features)[0]
        profile = self.le.inverse_transform([label_idx])[0]
        return profile

    def get_recommendation_bias(self, user_data):
        """
        Returns recommendation strategy hints based on predicted profile.
        """
        profile = self.predict(user_data)
        bias_map = {
            "diverse_explorer":  {"boost_new": True,  "boost_similar": False, "note": "You love variety — expect diverse picks!"},
            "casual_skeptic":    {"boost_new": False, "boost_similar": True,  "note": "Stick to proven hits for you."},
            "genre_loyalist":    {"boost_new": False, "boost_similar": True,  "note": "More of what you already love."},
            "new_user":          {"boost_new": True,  "boost_similar": False, "note": "Welcome! Showing you popular picks."},
            "power_user":        {"boost_new": True,  "boost_similar": True,  "note": "Advanced recommendations for a serious viewer."},
            "balanced_viewer":   {"boost_new": True,  "boost_similar": True,  "note": "Balanced mix of familiar and new."},
            "picky_viewer":      {"boost_new": False, "boost_similar": True,  "note": "Highly curated picks for your refined taste."},
        }
        result = bias_map.get(profile, {"boost_new": True, "boost_similar": True, "note": ""})
        result["profile"] = profile
        return result