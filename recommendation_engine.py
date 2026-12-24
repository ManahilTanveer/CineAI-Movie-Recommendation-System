import requests
import pandas as pd
import ast
import numpy as np
from collections import defaultdict

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from mood_detector import (
    MOOD_GENRE_MAP,
    get_genres_for_moods,
    get_movie_emotion_tags,
    GENRE_EMOTION_MAP,
)


# -------------------------------
# FETCH POSTER (called from app via cache — kept here for compatibility)
# -------------------------------
def fetch_poster(movie_title):
    api_key = "51bf9ad47505dfc56764c85aa9eeb4fd"
    url = f"https://api.themoviedb.org/3/search/movie?api_key={api_key}&query={movie_title}"
    try:
        data = requests.get(url, timeout=4).json()
        poster_path = data['results'][0]['poster_path']
        return "https://image.tmdb.org/t/p/w342/" + poster_path
    except Exception:
        return "https://via.placeholder.com/200x300?text=No+Image"


class MovieRecommender:

    def __init__(self):
        self.movies = None
        self.similarity = None
        self._genre_index = None

    # -------------------------------------------------------
    # DATA LOADING & PREPROCESSING
    # -------------------------------------------------------
    
    def load_data(self):
        # Load original TMDB datasets
        movies = pd.read_csv('dataset/tmdb_5000_movies.csv')
        credits = pd.read_csv('dataset/tmdb_5000_credits.csv')

        # Merge using movie IDs instead of titles
        movies = movies.merge(
            credits,
            left_on='id',
            right_on='movie_id',
            how='inner',
            validate='one_to_one',
            suffixes=('', '_credits')
        )

        self.movies = movies[[
            'movie_id', 'title', 'overview', 'genres', 'keywords',
            'cast', 'crew', 'vote_average', 'vote_count', 'popularity',
            'release_date', 'budget', 'revenue'
        ]].copy()

        # Load trained ML prediction files
        mood = pd.read_csv('dataset/movie_mood_predictions.csv')
        ann = pd.read_csv('dataset/movie_mood_ann_predictions.csv')
        popularity = pd.read_csv('dataset/movie_popularity_predictions.csv')
        clusters = pd.read_csv('dataset/movie_clusters.csv')

        # Keep prediction columns and avoid duplicate title columns
        mood = mood.drop(columns=['title'], errors='ignore')
        ann = ann.drop(columns=['title'], errors='ignore')
        popularity = popularity.drop(columns=['title'], errors='ignore')
        clusters = clusters.drop(columns=['title'], errors='ignore')

        # Give each model its own column names
        mood = mood.rename(columns={
            col: f'ml_{col}' for col in mood.columns
            if col != 'movie_id'
        })

        ann = ann.rename(columns={
            col: f'ann_{col}' for col in ann.columns
            if col != 'movie_id'
        })

        popularity = popularity.rename(columns={
            col: f'reg_{col}' for col in popularity.columns
            if col != 'movie_id'
        })

        clusters = clusters.rename(columns={
            'cluster': 'kmeans_cluster'
        })

        # Merge all trained model predictions
        for predictions in [mood, ann, popularity, clusters]:
            self.movies = self.movies.merge(
                predictions,
                on='movie_id',
                how='left',
                validate='one_to_one'
            )

        self.movies.dropna(
            subset=['title', 'overview', 'genres', 'keywords',
                    'cast', 'crew'],
            inplace=True
        )

        self.movies.reset_index(drop=True, inplace=True)


    def _convert(self, obj):
        try:
            return [i['name'] for i in ast.literal_eval(obj)]
        except Exception:
            return []

    def _get_director(self, obj):
        try:
            return [i['name'] for i in ast.literal_eval(obj) if i['job'] == 'Director']
        except Exception:
            return []

    def clean_data(self):
        self.movies['genres_list']   = self.movies['genres'].apply(self._convert)
        self.movies['keywords_list'] = self.movies['keywords'].apply(self._convert)
        self.movies['cast_list']     = self.movies['cast'].apply(self._convert)
        self.movies['crew_list']     = self.movies['crew'].apply(self._get_director)

        def join_ns(lst):
            return [i.replace(" ", "") for i in lst]

        self.movies['genres_fmt']   = self.movies['genres_list'].apply(join_ns)
        self.movies['keywords_fmt'] = self.movies['keywords_list'].apply(join_ns)
        self.movies['cast_fmt']     = self.movies['cast_list'].apply(lambda x: join_ns(x[:5]))
        self.movies['crew_fmt']     = self.movies['crew_list'].apply(join_ns)

        self.movies['tags'] = (
            self.movies['overview'] + " " +
            self.movies['genres_fmt'].apply(lambda x: " ".join(x)) + " " +
            self.movies['keywords_fmt'].apply(lambda x: " ".join(x)) + " " +
            self.movies['cast_fmt'].apply(lambda x: " ".join(x)) + " " +
            self.movies['crew_fmt'].apply(lambda x: " ".join(x))
        )
        self.movies['tags'] = self.movies['tags'].apply(lambda x: x.lower())
        self.movies['emotion_tags'] = self.movies['genres_list'].apply(get_movie_emotion_tags)

        C = self.movies['vote_average'].mean()
        m = self.movies['vote_count'].quantile(0.70)
        self.movies['weighted_rating'] = (
            (self.movies['vote_count'] / (self.movies['vote_count'] + m)) * self.movies['vote_average'] +
            (m / (self.movies['vote_count'] + m)) * C
        )

        self._genre_index = defaultdict(list)
        for idx, row in self.movies.iterrows():
            for g in row['genres_list']:
                self._genre_index[g].append(idx)

    def create_similarity(self):
        tfidf   = TfidfVectorizer(max_features=5000, stop_words='english')
        vectors = tfidf.fit_transform(self.movies['tags']).toarray()
        self.similarity = cosine_similarity(vectors)

    # -------------------------------------------------------
    # HELPERS
    # -------------------------------------------------------
    def _get_movie_index(self, title):
        matches = self.movies[self.movies['title'] == title]
        if matches.empty:
            return None
        return matches.index[0]

    def _mood_filter_indices(self, moods):
        if isinstance(moods, str):
            moods = [moods]

        moods = [str(m).strip().lower() for m in moods]

        if not moods or "general" in moods:
            return set(self.movies.index.tolist())

        # Map existing app mood names to trained ML columns
        mood_columns = {
            "happy": "ml_Happy",
            "sad": "ml_Sad",
            "relaxed": "ml_Relaxed",
            "excited": "ml_Excited",
            "romantic": "ml_Romantic",
            "motivated": "ml_Motivated",
            "motivational": "ml_Motivated",
        }

        indices = set()
        genre_moods = []

        for mood in moods:
            column = mood_columns.get(mood)

            if column and column in self.movies.columns:
                matched = self.movies.index[
                    pd.to_numeric(
                        self.movies[column], errors="coerce"
                    ).fillna(0).eq(1)
                ]
                indices.update(matched.tolist())
            else:
                genre_moods.append(mood)

        # Keep the existing genre-based system for other moods
        if genre_moods:
            target_genres = get_genres_for_moods(genre_moods)

            for genre in target_genres:
                indices.update(self._genre_index.get(genre, []))

        # Avoid returning an empty recommendation pool
        if not indices:
            return set(self.movies.index.tolist())

        return indices


    def _build_result(self, indices_scores, n=5, reason_fn=None, user_data=None, exclude=None):
        exclude = exclude or set()
        results = []
        for idx, base_score in indices_scores:
            row   = self.movies.iloc[idx]
            title = row['title']
            if title in exclude:
                continue
            feedback = 0
            if user_data:
                feedback = user_data.get("feedback_weights", {}).get(title, 0)
                if title in user_data.get("dislikes", []):
                    continue
                watched = [w["title"] if isinstance(w, dict) else w for w in user_data.get("watch_history", [])]
                if title in watched:
                    continue
            final_score = base_score + feedback * 0.1
            reason = reason_fn(row, base_score, feedback) if reason_fn else ""
            results.append((title, idx, final_score, reason))

        results.sort(key=lambda x: x[2], reverse=True)
        results = results[:n]

        names, posters, reasons, meta = [], [], [], []
        for title, idx, score, reason in results:
            row = self.movies.iloc[idx]
            names.append(title)
            posters.append(fetch_poster(title))
            reasons.append(reason)
            meta.append({
                "vote_average":    round(row['vote_average'], 1),
                "weighted_rating": round(row['weighted_rating'], 2),
                "popularity":      round(row['popularity'], 1),
                "genres":          row['genres_list'],
                "emotion_tags":    row['emotion_tags'],
                "score":           round(score, 2),
            })
        return names, posters, reasons, meta

    # -------------------------------------------------------
    # 1. CONTENT-BASED FILTERING
    # -------------------------------------------------------
    
    def recommend(self, movie_name, moods=None, user_data=None, n=5):
        moods = moods or ["general"]

        if isinstance(moods, str):
            moods = [moods]

        moods = [str(m).strip().lower() for m in moods]

        idx = self._get_movie_index(movie_name)

        if idx is None:
            return [], [], [], []

        # Get content similarity scores
        similarity_scores = self.similarity[idx]

        # Normalize predicted popularity into percentile scores
        popularity_scores = pd.to_numeric(
            self.movies["reg_predicted_popularity"],
            errors="coerce"
        ).fillna(0).rank(pct=True)

        # Identify selected moods supported by the trained classifier
        mood_columns = {
            "happy": "ml_Happy_probability",
            "sad": "ml_Sad_probability",
            "relaxed": "ml_Relaxed_probability",
            "excited": "ml_Excited_probability",
            "romantic": "ml_Romantic_probability",
            "motivated": "ml_Motivated_probability",
            "motivational": "ml_Motivated_probability",
        }

        selected_columns = [
            mood_columns[mood]
            for mood in moods
            if mood in mood_columns
            and mood_columns[mood] in self.movies.columns
        ]

        ml_mood_selected = (
            selected_columns
            and len(selected_columns) == len(moods)
        )

        # Create a wider candidate pool using content and ML mood predictions
        candidate_indices = set(
            np.argsort(similarity_scores)[-201:].tolist()
        )

        if ml_mood_selected:
            mood_probabilities = self.movies[selected_columns].apply(
                pd.to_numeric, errors="coerce"
            ).fillna(0)

            mood_scores = mood_probabilities.max(axis=1)

            top_mood_indices = mood_scores.nlargest(200).index
            candidate_indices.update(top_mood_indices.tolist())

        elif "general" not in moods:
            # Preserve support for other existing mood categories
            mood_indices = self._mood_filter_indices(moods)
            candidate_indices.intersection_update(mood_indices)

        # Remove the selected movie itself
        candidate_indices.discard(idx)

        candidates = []

        for i in candidate_indices:
            content_score = float(similarity_scores[i])
            popularity_score = float(popularity_scores.iloc[i])

            if ml_mood_selected:
                mood_score = float(mood_scores.iloc[i])

                final_score = (
                    content_score * 0.55
                    + mood_score * 0.30
                    + popularity_score * 0.15
                )
            else:
                mood_score = 0

                final_score = (
                    content_score * 0.75
                    + popularity_score * 0.25
                )

            candidates.append((i, final_score))

        candidates.sort(key=lambda x: x[1], reverse=True)

        mood_label = ", ".join(moods)

        def reason_fn(row, base_score, feedback):
            parts = [
                f"🎯 Similar to {movie_name}",
                f"ML recommendation score: {base_score:.3f}",
                f"Predicted popularity: {row['reg_predicted_popularity']:.2f}"
            ]

            if ml_mood_selected:
                parts.append(
                    f"Mood match ({mood_label}): "
                    f"{mood_scores.loc[row.name]:.1%}"
                )

            return " | ".join(parts)

        return self._build_result(
            candidates,
            n=n,
            reason_fn=reason_fn,
            user_data=user_data
        )

    # -------------------------------------------------------
    # 2. MOOD-ONLY RECOMMENDATION
    # -------------------------------------------------------
    def recommend_by_mood(self, moods, user_data=None, n=5):
        if isinstance(moods, str):
            moods = [moods]

        mood_indices = self._mood_filter_indices(moods)

        if not mood_indices or "general" in moods:
            pool = self.movies
        else:
            pool = self.movies.loc[list(mood_indices)]

        if len(pool) < n:
            pool = self.movies

        pool_sorted = pool.sort_values("weighted_rating", ascending=False)
        top_pool    = pool_sorted.head(60)
        # deterministic top-n rather than random sample for consistency
        sampled     = top_pool.head(n * 4)

        candidates = [(idx, row['weighted_rating']) for idx, row in sampled.iterrows()]
        mood_label = " + ".join(moods)

        def reason_fn(row, base_score, feedback):
            emotions   = row['emotion_tags'][:3]
            emo_str    = ", ".join(emotions) if emotions else "General"
            return (f"🧠 Mood: **{mood_label}** | Emotion tags: {emo_str} | Rating: {row['vote_average']:.1f}⭐")

        return self._build_result(candidates, n=n, reason_fn=reason_fn, user_data=user_data)

    # -------------------------------------------------------
    # 3. PERSONAL AI  (FIX: correct genre fallback)
    # -------------------------------------------------------
    
    def recommend_for_user(self, user_data, n=5):
        # -----------------------------------------
        # 1. READ THE ACTIVE PROFILE'S PREFERENCES
        # -----------------------------------------
        user_data = user_data or {}

        likes = user_data.get("likes", [])
        favorites = user_data.get("favorites", [])
        watch_history = user_data.get("watch_history", [])
        ratings = user_data.get("ratings", {})

        genre_counts = user_data.get("genre_counts", {})
        disliked_genres = user_data.get("disliked_genres", {})

        # Normalize old and new watch-history formats
        watched_titles = [
            item["title"] if isinstance(item, dict) else item
            for item in watch_history
        ]

        # -----------------------------------------
        # 2. BUILD PERSONALIZATION SOURCES
        # -----------------------------------------
        # Higher weight = stronger preference signal
        source_weights = {
            "favorite": 1.00,
            "liked": 0.90,
            "highly rated": 0.85,
            "watched": 0.60,
        }

        seed_sources = {}

        def add_seed(title, source):
            if not isinstance(title, str) or not title.strip():
                return

            title = title.strip()

            # Keep the strongest source for each movie
            current = seed_sources.get(title)

            if (
                current is None
                or source_weights[source] > source_weights[current]
            ):
                seed_sources[title] = source

        for title in watched_titles:
            add_seed(title, "watched")

        for title in likes:
            add_seed(title, "liked")

        for title in favorites:
            add_seed(title, "favorite")

        # Highly rated movies also indicate positive preference
        for title, rating in ratings.items():
            try:
                if float(rating) >= 4:
                    add_seed(title, "highly rated")
            except (TypeError, ValueError):
                continue

        # -----------------------------------------
        # 3. PREPARE ML SCORES
        # -----------------------------------------
        popularity_scores = pd.to_numeric(
            self.movies["reg_predicted_popularity"],
            errors="coerce"
        ).fillna(0).rank(pct=True)

        # Calculate normalized positive genre preferences
        all_genres = set(genre_counts) | set(disliked_genres)

        net_genres = {
            genre: max(
                0,
                float(genre_counts.get(genre, 0))
                - float(disliked_genres.get(genre, 0))
            )
            for genre in all_genres
        }

        max_genre_count = max(net_genres.values(), default=0)

        genre_preferences = {
            genre: count / max_genre_count
            for genre, count in net_genres.items()
        } if max_genre_count > 0 else {}

        # Normalize disliked genre strength
        max_disliked_count = max(
            [float(v) for v in disliked_genres.values()],
            default=0
        )

        disliked_preferences = {
            genre: float(count) / max_disliked_count
            for genre, count in disliked_genres.items()
        } if max_disliked_count > 0 else {}

        # -----------------------------------------
        # 4. MATCH PERSONAL MOVIES TO THE DATASET
        # -----------------------------------------
        seed_indices = set()
        source_by_index = {}

        for title, source in seed_sources.items():
            movie_idx = self._get_movie_index(title)

            if movie_idx is not None:
                seed_indices.add(movie_idx)
                source_by_index[movie_idx] = (title, source)

        # Find clusters represented by the user's movies
        seed_clusters = set()

        if seed_indices:
            seed_clusters = set(
                pd.to_numeric(
                    self.movies.loc[
                        list(seed_indices), "kmeans_cluster"
                    ],
                    errors="coerce"
                ).dropna().tolist()
            )

        # -----------------------------------------
        # 5. SCORE EVERY CANDIDATE
        # -----------------------------------------
        candidate_scores = {}
        candidate_details = {}

        for idx in self.movies.index:
            row = self.movies.iloc[idx]
            title = row["title"]

            # Never recommend movies already watched,
            # liked, favorited, rated, or disliked.
            if title in watched_titles:
                continue

            if title in likes or title in favorites:
                continue

            if title in ratings or title in user_data.get("dislikes", []):
                continue

            if idx in seed_indices:
                continue

            movie_genres = row["genres_list"]

            # Genre preference score (0 to 1)
            genre_values = [
                genre_preferences.get(genre, 0)
                for genre in movie_genres
            ]

            genre_score = (
                sum(genre_values) / len(movie_genres)
                if movie_genres else 0
            )

            # Disliked genre penalty
            dislike_values = [
                disliked_preferences.get(genre, 0)
                for genre in movie_genres
            ]

            genre_penalty = (
                sum(dislike_values) / len(movie_genres)
                if movie_genres else 0
            )

            # Find the strongest weighted similarity
            # and identify the movie behind that match.
            best_similarity = 0
            best_source = None

            for seed_idx in seed_indices:
                source_title, source_type = source_by_index[seed_idx]

                similarity = float(
                    self.similarity[seed_idx][idx]
                )

                weighted_similarity = (
                    similarity * source_weights[source_type]
                )

                if weighted_similarity > best_similarity:
                    best_similarity = weighted_similarity
                    best_source = (source_title, source_type)

            # K-Means cluster match
            cluster_match = (
                1.0
                if row["kmeans_cluster"] in seed_clusters
                else 0.0
            )

            # Final hybrid personalization score
            score = (
                best_similarity * 0.35
                + genre_score * 0.35
                + cluster_match * 0.15
                + popularity_scores.loc[idx] * 0.15
                - genre_penalty * 0.20
            )

            candidate_scores[idx] = float(score)

            candidate_details[idx] = {
                "source": best_source,
                "genre_score": genre_score,
                "cluster_match": cluster_match,
            }

        # -----------------------------------------
        # 6. HANDLE USERS WITH NO MATCHING SEEDS
        # -----------------------------------------
        # Genre preferences and popularity still work
        # when a profile has no recognized seed movies.
        if not candidate_scores:
            return [], [], [], []

        # -----------------------------------------
        # 7. GENERATE EXPLANATIONS
        # -----------------------------------------
        def reason_fn(row, base_score, feedback):
            details = candidate_details[row.name]

            source = details["source"]

            if source:
                source_title, source_type = source

                explanation = (
                    f"Similar to your {source_type} movie: "
                    f"{source_title}"
                )
            elif details["genre_score"] > 0:
                matching_genres = [
                    genre for genre in row["genres_list"]
                    if genre_preferences.get(genre, 0) > 0
                ]

                explanation = (
                    "Matches your preferred genres: "
                    + ", ".join(matching_genres)
                )
            else:
                explanation = "Personalized using predicted popularity"

            return (
                f"Personal AI | {explanation} | "
                f"Genre match: {details['genre_score']:.2f} | "
                f"Predicted popularity: "
                f"{row['reg_predicted_popularity']:.2f}"
            )

        # -----------------------------------------
        # 8. RETURN RECOMMENDATIONS
        # -----------------------------------------
        candidates = sorted(
            candidate_scores.items(),
            key=lambda item: item[1],
            reverse=True
        )

        return self._build_result(
            candidates,
            n=n,
            reason_fn=reason_fn,
            user_data=user_data
        )

    # -------------------------------------------------------
    # 4. HYBRID AI  (FIX: wider candidate pool includes mood movies)
    # -------------------------------------------------------
    
    def smart_recommend(self, movie_name, moods, user_data, n=5):
        user_data = user_data or {}

        if isinstance(moods, str):
            moods = [moods]

        moods = [str(m).strip().lower() for m in moods]
        if not moods:
            moods = ["general"]

        idx = self._get_movie_index(movie_name)

        if idx is None:
            return self.recommend_by_mood(
                moods, user_data=user_data, n=n
            )

        # 1. Content similarity to selected movie
        content_scores = self.similarity[idx]

        # 2. Predicted popularity from trained regression model
        popularity_scores = pd.to_numeric(
            self.movies["reg_predicted_popularity"],
            errors="coerce"
        ).fillna(0).rank(pct=True)

        # 3. Trained Random Forest mood probabilities
        mood_columns = {
            "happy": "ml_Happy_probability",
            "sad": "ml_Sad_probability",
            "relaxed": "ml_Relaxed_probability",
            "excited": "ml_Excited_probability",
            "romantic": "ml_Romantic_probability",
            "motivated": "ml_Motivated_probability",
            "motivational": "ml_Motivated_probability",
        }

        selected_columns = [
            mood_columns[mood]
            for mood in moods
            if mood in mood_columns
            and mood_columns[mood] in self.movies.columns
        ]

        ml_mood_selected = (
            "general" not in moods
            and len(selected_columns) == len(moods)
        )

        mood_scores = None
        mood_indices = set()

        if ml_mood_selected:
            probabilities = self.movies[selected_columns].apply(
                pd.to_numeric, errors="coerce"
            ).fillna(0)

            mood_scores = probabilities.max(axis=1)

        elif "general" not in moods:
            # Fallback for moods outside the trained six labels
            mood_indices = self._mood_filter_indices(moods)

        # 4. Find clusters of the user's liked and favorite movies
        seed_movies = list(dict.fromkeys(
            user_data.get("favorites", [])
            + user_data.get("likes", [])
        ))

        seed_indices = set()

        for title in seed_movies:
            seed_idx = self._get_movie_index(title)
            if seed_idx is not None:
                seed_indices.add(seed_idx)

        seed_clusters = set(
            pd.to_numeric(
                self.movies.loc[
                    list(seed_indices), "kmeans_cluster"
                ],
                errors="coerce"
            ).dropna().tolist()
        )

        # 5. Build a wider candidate pool
        candidate_indices = set(
            np.argsort(content_scores)[-400:].tolist()
        )

        if ml_mood_selected:
            candidate_indices.update(
                mood_scores.nlargest(300).index.tolist()
            )
        elif mood_indices:
            candidate_indices.update(mood_indices)

        if seed_clusters:
            cluster_matches = self.movies.index[
                self.movies["kmeans_cluster"].isin(seed_clusters)
            ]
            candidate_indices.update(cluster_matches.tolist())

        candidate_indices.discard(idx)
        candidate_indices.difference_update(seed_indices)

        # 6. Calculate hybrid ML scores
        preferred_genres = list(
            user_data.get("genre_counts", {}).keys()
        )
        disliked_genres = list(
            user_data.get("disliked_genres", {}).keys()
        )

        candidate_scores = {}

        for candidate_idx in candidate_indices:
            row = self.movies.iloc[candidate_idx]

            # Content similarity score
            content_score = float(content_scores[candidate_idx])

            # Mood probability or legacy mood match
            if ml_mood_selected:
                mood_score = float(mood_scores.loc[candidate_idx])
            elif "general" not in moods:
                mood_score = (
                    1.0 if candidate_idx in mood_indices else 0.0
                )
            else:
                mood_score = 0.0

            # Predicted popularity percentile
            popularity_score = float(
                popularity_scores.loc[candidate_idx]
            )

            # K-Means cluster match
            cluster = row["kmeans_cluster"]
            cluster_score = (
                1.0
                if pd.notna(cluster) and cluster in seed_clusters
                else 0.0
            )

            # User's genre preferences
            genre_match = sum(
                1 for genre in row["genres_list"]
                if genre in preferred_genres
            )
            genre_penalty = sum(
                1 for genre in row["genres_list"]
                if genre in disliked_genres
            )

            genre_score = (
                min(genre_match / 3, 1.0)
                - min(genre_penalty / 3, 1.0)
            )

            # Hybrid weighting
            if ml_mood_selected:
                total_score = (
                    content_score * 0.35
                    + mood_score * 0.30
                    + popularity_score * 0.20
                    + cluster_score * 0.10
                    + genre_score * 0.05
                )
            elif "general" in moods:
                total_score = (
                    content_score * 0.55
                    + popularity_score * 0.25
                    + cluster_score * 0.15
                    + genre_score * 0.05
                )
            else:
                total_score = (
                    content_score * 0.50
                    + mood_score * 0.15
                    + popularity_score * 0.20
                    + cluster_score * 0.10
                    + genre_score * 0.05
                )

            candidate_scores[candidate_idx] = {
                "total": float(total_score),
                "content": content_score,
                "mood": mood_score,
                "popularity": popularity_score,
                "cluster": cluster_score,
                "genre": genre_score,
            }

        candidates = sorted(
            candidate_scores.items(),
            key=lambda item: item[1]["total"],
            reverse=True
        )

        mood_label = " + ".join(moods)

        def reason_fn(row, base_score, feedback):
            scores = candidate_scores[row.name]

            parts = [
                "🔥 Hybrid ML",
                f"Content: {scores['content']:.2f}",
            ]

            if ml_mood_selected or "general" not in moods:
                parts.append(
                    f"Mood match: {scores['mood']:.1%}"
                )

            parts.extend([
                f"Predicted popularity: "
                f"{row['reg_predicted_popularity']:.2f}",
                f"K-Means match: "
                f"{'Yes' if scores['cluster'] else 'No'}",
                f"Total score: {scores['total']:.3f}",
            ])

            return " | ".join(parts)

        return self._build_result(
            [(idx, scores["total"]) for idx, scores in candidates],
            n=n,
            reason_fn=reason_fn,
            user_data=user_data
        )


    # -------------------------------------------------------
    # 5. MOOD + GOAL BASED
    # -------------------------------------------------------
     
    def recommend_by_mood(self, moods, user_data=None, n=5):
        if isinstance(moods, str):
            moods = [moods]

        moods = [str(m).strip().lower() for m in moods]

        mood_columns = {
            "happy": "ml_Happy_probability",
            "sad": "ml_Sad_probability",
            "relaxed": "ml_Relaxed_probability",
            "excited": "ml_Excited_probability",
            "romantic": "ml_Romantic_probability",
            "motivated": "ml_Motivated_probability",
            "motivational": "ml_Motivated_probability",
        }

        # Identify moods supported by the trained classifier
        selected_columns = [
            mood_columns[mood]
            for mood in moods
            if mood in mood_columns
            and mood_columns[mood] in self.movies.columns
        ]

        # Use trained ML probabilities for the six supported moods
        if selected_columns and len(selected_columns) == len(moods):
            probabilities = self.movies[selected_columns].apply(
                pd.to_numeric, errors="coerce"
            ).fillna(0)

            # Multiple selected moods use OR-style matching:
            # rank each movie by its strongest selected mood probability.
            scores = probabilities.max(axis=1)

            top_indices = scores.sort_values(
                ascending=False
            ).head(max(n * 4, 60)).index

            candidates = [
                (idx, float(scores.loc[idx]))
                for idx in top_indices
            ]

            mood_label = " + ".join(moods)

            def reason_fn(row, base_score, feedback):
                return (
                    f"🧠 ML Mood: {mood_label.title()} | "
                    f"Predicted probability: {base_score:.2%} | "
                    f"Rating: {row['vote_average']:.1f}⭐"
                )

            return self._build_result(
                candidates,
                n=n,
                reason_fn=reason_fn,
                user_data=user_data
            )

        # Preserve existing handling for other moods not supported
        # by the six-label trained classifier.
        mood_indices = self._mood_filter_indices(moods)

        if not mood_indices or "general" in moods:
            pool = self.movies
        else:
            pool = self.movies.loc[list(mood_indices)]

        if len(pool) < n:
            pool = self.movies

        pool_sorted = pool.sort_values(
            "weighted_rating", ascending=False
        )
        sampled = pool_sorted.head(max(n * 4, 60))

        candidates = [
            (idx, row['weighted_rating'])
            for idx, row in sampled.iterrows()
        ]

        mood_label = " + ".join(moods)

        def reason_fn(row, base_score, feedback):
            emotions = row['emotion_tags'][:3]
            emo_str = ", ".join(emotions) if emotions else "General"
            return (
                f"🧠 Mood: {mood_label} | "
                f"Emotion tags: {emo_str} | "
                f"Rating: {row['vote_average']:.1f}⭐"
            )

        return self._build_result(
            candidates,
            n=n,
            reason_fn=reason_fn,
            user_data=user_data
        )
    
    # -------------------------------------------------------
    # ANN MOOD RECOMMENDATIONS
    # -------------------------------------------------------

    def recommend_by_mood_ann(self, moods, user_data=None, n=5):
        if isinstance(moods, str):
            moods = [moods]

        moods = [str(m).strip().lower() for m in moods]

        mood_columns = {
            "happy": "ann_Happy_probability",
            "sad": "ann_Sad_probability",
            "relaxed": "ann_Relaxed_probability",
            "excited": "ann_Excited_probability",
            "romantic": "ann_Romantic_probability",
            "motivated": "ann_Motivated_probability",
            "motivational": "ann_Motivated_probability",
        }

        selected_columns = [
            mood_columns[mood]
            for mood in moods
            if mood in mood_columns
            and mood_columns[mood] in self.movies.columns
        ]

        # ANN supports the six trained mood labels
        if not selected_columns or len(selected_columns) != len(moods):
            return [], [], [], []

        probabilities = self.movies[selected_columns].apply(
            pd.to_numeric, errors="coerce"
        ).fillna(0)

        # Multiple moods use OR-style matching
        scores = probabilities.max(axis=1)

        top_indices = scores.sort_values(
            ascending=False
        ).head(max(n * 4, 60)).index

        candidates = [
            (idx, float(scores.loc[idx]))
            for idx in top_indices
        ]

        mood_label = " + ".join(moods)

        def reason_fn(row, base_score, feedback):
            return (
                f"🧠 ANN Mood: {mood_label.title()} | "
                f"ANN predicted probability: {base_score:.2%} | "
                f"Rating: {row['vote_average']:.1f}⭐"
            )

        return self._build_result(
            candidates,
            n=n,
            reason_fn=reason_fn,
            user_data=user_data
        )

    # -------------------------------------------------------
    # 6. TRENDING
    # -------------------------------------------------------

    def get_trending_movies(self, user_data=None, n=5):
        # Rank movies using the trained popularity regression model
        top = self.movies.sort_values(
            "reg_predicted_popularity",
            ascending=False
        ).head(60)

        sampled = top.head(n * 3)

        candidates = [
            (idx, row['reg_predicted_popularity'])
            for idx, row in sampled.iterrows()
        ]

        def reason_fn(row, base_score, feedback):
            return (
                f"🔥 ML Trending | "
                f"Predicted popularity: {base_score:.2f} | "
                f"Actual popularity: {row['popularity']:.2f} | "
                f"Rating: {row['vote_average']:.1f}⭐"
            )

        return self._build_result(
            candidates,
            n=n,
            reason_fn=reason_fn,
            user_data=user_data
        )


    # -------------------------------------------------------
    # UTILITY
    # -------------------------------------------------------
    def get_movie_info(self, title):
        idx = self._get_movie_index(title)
        if idx is None:
            return {}
        row = self.movies.iloc[idx]
        return {
            "title":           row['title'],
            "genres":          row['genres_list'],
            "vote_average":    round(row['vote_average'], 1),
            "weighted_rating": round(row['weighted_rating'], 2),
            "popularity":      round(row['popularity'], 1),
            "vote_count":      int(row['vote_count']),
            "emotion_tags":    row['emotion_tags'],
        }