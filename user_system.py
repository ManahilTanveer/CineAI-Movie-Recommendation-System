import json
import os
from datetime import datetime


class UserSystem:

    def __init__(self, profile_name="default"):
        self.profiles_file = "user_profiles.json"
        self.current_profile = profile_name

        if not os.path.exists(self.profiles_file):
            with open(self.profiles_file, "w") as f:
                json.dump({}, f, indent=4)

    # -------------------------------
    # PROFILE MANAGEMENT
    # -------------------------------
    def _load_profiles(self):
        with open(self.profiles_file, "r") as f:
            return json.load(f)

    def _save_profiles(self, profiles):
        with open(self.profiles_file, "w") as f:
            json.dump(profiles, f, indent=4)

    def get_all_profiles(self):
        return list(self._load_profiles().keys())

    def create_profile(self, name, avatar="🎬"):
        profiles = self._load_profiles()
        if name not in profiles:
            profiles[name] = self._default_data()
            profiles[name]["avatar"] = avatar
            self._save_profiles(profiles)
        return True

    def delete_profile(self, name):
        profiles = self._load_profiles()
        if name in profiles:
            del profiles[name]
            self._save_profiles(profiles)

    def switch_profile(self, name):
        self.current_profile = name

    # -------------------------------
    # SCHEMA
    # -------------------------------
    def _default_data(self):
        return {
            "avatar": "🎬",
            "created_at": datetime.now().strftime("%Y-%m-%d"),
            "history": [],
            "watch_history": [],
            "likes": [],
            "dislikes": [],
            "favorites": [],
            "ratings": {},
            "mood_history": [],
            "genre_counts": {},
            "disliked_genres": {},
            "feedback_weights": {},
        }

    # -------------------------------
    # RAW IO (profile-scoped)
    # -------------------------------
    def load_data(self):
        profiles = self._load_profiles()
        if self.current_profile not in profiles:
            self.create_profile(self.current_profile)
            profiles = self._load_profiles()
        data = profiles[self.current_profile]
        # migrate missing keys
        defaults = self._default_data()
        updated = False
        for key, val in defaults.items():
            if key not in data:
                data[key] = val
                updated = True
        if updated:
            profiles[self.current_profile] = data
            self._save_profiles(profiles)
        return data

    def save_data(self, data):
        profiles = self._load_profiles()
        profiles[self.current_profile] = data
        self._save_profiles(profiles)

    # -------------------------------
    # HISTORY
    # -------------------------------
    def add_to_history(self, entry):
        data = self.load_data()
        if entry not in data["history"]:
            data["history"].append(entry)
        self.save_data(data)

    def add_to_watch_history(self, title, genres=None, mood=None):
        data = self.load_data()

        # Support both old string entries and newer dictionary entries
        existing_titles = [
            w["title"] if isinstance(w, dict) else w
            for w in data["watch_history"]
        ]

        # Only record and update genre preferences once per movie
        if title not in existing_titles:
            record = {
                "title": title,
                "watched_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "genres": genres or [],
                "mood_at_time": mood or "unknown"
            }

            data["watch_history"].append(record)

            for genre in (genres or []):
                data["genre_counts"][genre] = (
                    data["genre_counts"].get(genre, 0) + 1
                )

        self.save_data(data)

    def add_mood_entry(self, mood, goals=None):
        data = self.load_data()
        data["mood_history"].append({
            "mood": mood,
            "goals": goals or [],
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M")
        })
        self.save_data(data)

    def like_movie(self, movie, genres=None):
        data = self.load_data()
        if movie not in data["likes"]:
            data["likes"].append(movie)
        if movie in data["dislikes"]:
            data["dislikes"].remove(movie)
        data["feedback_weights"][movie] = data["feedback_weights"].get(movie, 0) + 3
        for g in (genres or []):
            data["genre_counts"][g] = data["genre_counts"].get(g, 0) + 2
        self.save_data(data)

    def dislike_movie(self, movie, genres=None):
        data = self.load_data()
        if movie not in data["dislikes"]:
            data["dislikes"].append(movie)
        if movie in data["likes"]:
            data["likes"].remove(movie)
        data["feedback_weights"][movie] = data["feedback_weights"].get(movie, 0) - 3
        for g in (genres or []):
            data["disliked_genres"][g] = data["disliked_genres"].get(g, 0) + 1
        self.save_data(data)

    def add_to_favorites(self, movie, genres=None):
        data = self.load_data()
        if movie not in data["favorites"]:
            data["favorites"].append(movie)
        data["feedback_weights"][movie] = data["feedback_weights"].get(movie, 0) + 5
        for g in (genres or []):
            data["genre_counts"][g] = data["genre_counts"].get(g, 0) + 3
        self.save_data(data)

    def rate_movie(self, movie, rating, genres=None):
        data = self.load_data()
        data["ratings"][movie] = rating
        weight_map = {1: -4, 2: -2, 3: 0, 4: 2, 5: 4}
        data["feedback_weights"][movie] = data["feedback_weights"].get(movie, 0) + weight_map.get(rating, 0)
        for g in (genres or []):
            if rating >= 4:
                data["genre_counts"][g] = data["genre_counts"].get(g, 0) + 1
            elif rating <= 2:
                data["disliked_genres"][g] = data["disliked_genres"].get(g, 0) + 1
        self.save_data(data)

    def get_user_data(self):
        return self.load_data()

    def get_preferred_genres(self, top_n=3):
        data = self.load_data()
        genre_counts = data.get("genre_counts", {})
        disliked = data.get("disliked_genres", {})
        net = {}
        all_genres = set(list(genre_counts.keys()) + list(disliked.keys()))
        for g in all_genres:
            net[g] = genre_counts.get(g, 0) - disliked.get(g, 0)
        sorted_genres = sorted(net.items(), key=lambda x: x[1], reverse=True)
        return [g for g, _ in sorted_genres[:top_n]]

    def get_feedback_weight(self, movie_title):
        data = self.load_data()
        return data["feedback_weights"].get(movie_title, 0)

    def reset_data(self):
        data = self._default_data()
        profiles = self._load_profiles()
        profiles[self.current_profile] = data
        self._save_profiles(profiles)