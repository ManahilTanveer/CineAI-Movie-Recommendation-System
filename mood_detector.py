import re
from collections import defaultdict


# -------------------------------
# EMOTION LABELS FOR MOVIES
# These are applied at recommendation time based on genre/keyword combos
# -------------------------------
GENRE_EMOTION_MAP = {
    "Comedy":       ["happy", "fun", "lighthearted"],
    "Family":       ["happy", "wholesome", "warm"],
    "Drama":        ["sad", "emotional", "thoughtful", "motivational"],
    "Romance":      ["romantic", "warm", "hopeful"],
    "Thriller":     ["tense", "suspenseful", "thrilling"],
    "Horror":       ["scary", "fearful", "dark"],
    "History":      ["motivational", "inspiring", "thoughtful"],
    "Animation":    ["relaxed", "fun", "wholesome"],
    "Fantasy":      ["relaxed", "adventurous", "wonder"],
    "Action":       ["excited", "thrilling", "energetic"],
    "Adventure":    ["adventurous", "exciting", "fun"],
    "Science Fiction": ["wonder", "curious", "thrilling"],
    "Mystery":      ["curious", "suspenseful", "tense"],
    "Music":        ["happy", "relaxed", "romantic"],
    "Documentary":  ["thoughtful", "inspiring", "curious"],
    "Crime":        ["tense", "dark", "suspenseful"],
    "War":          ["motivational", "emotional", "dark"],
    "Western":      ["adventurous", "thrilling"],
    "TV Movie":     ["relaxed", "general"],
}

# -------------------------------
# GOAL → MOOD MAPPING
# -------------------------------
GOAL_MOOD_MAP = {
    "feel better":       "happy",
    "cheer up":          "happy",
    "laugh":             "happy",
    "have fun":          "happy",
    "cry it out":        "sad",
    "emotional release": "sad",
    "romance":           "romantic",
    "date night":        "romantic",
    "get scared":        "horror",
    "adrenaline":        "thriller",
    "stay awake":        "thriller",
    "be inspired":       "motivational",
    "motivation":        "motivational",
    "wind down":         "relaxed",
    "sleep":             "relaxed",
    "chill":             "relaxed",
    "adventure":         "adventure",
    "action":            "action",
    "learn something":   "documentary",
    "think":             "documentary",
    # Additional natural-language goal phrases
    "feel happy":          "happy",
    "feel happier":        "happy",
    "feel relaxed":        "relaxed",
    "feel calm":           "relaxed",
    "feel motivated":      "motivational",
    "get motivated":       "motivational",
    "feel inspired":       "motivational",
    "something inspiring": "motivational",
    "something funny":     "happy",
    "watch comedy":        "happy",
    "feel emotional":      "sad",
    "watch romance":       "romantic",
    "watch something scary": "horror",
    "watch something exciting": "thriller",
    "learn something new": "documentary",
    "explore something":   "adventure",
    "happy":       "happy",
    "relaxed":     "relaxed",
    "motivated":   "motivational",
    "inspired":    "motivational",
    "excited":     "excited",
    "peaceful":    "relaxed",
}

# -------------------------------
# MOOD → GENRE MAPPING (expanded)
# -------------------------------
MOOD_GENRE_MAP = {
    "happy":        ["Comedy", "Family", "Animation", "Music"],
    "sad":          ["Drama", "Romance"],
    "romantic":     ["Romance", "Music", "Drama"],
    "thriller":     ["Thriller", "Mystery", "Crime"],
    "horror":       ["Horror"],
    "motivational": ["motivation", "motivated", "inspire", "inspired", "success", "goal", "achieve", "determined"],
    "relaxed":      ["Animation", "Fantasy", "Family", "Music"],
    "adventure":    ["Adventure", "Fantasy", "Action"],
    "action":       ["Action", "Thriller", "Adventure"],
    "documentary":  ["Documentary", "History"],
    "general":      [],
}

# -------------------------------
# EMOTION KEYWORDS (expanded)
# -------------------------------
MOOD_KEYWORDS = {
    "happy":        ["happy", "excited", "joy", "fun", "great", "awesome", "cheerful",
                     "amazing", "wonderful", "delighted", "elated", "good mood", "upbeat"],
    "sad":          ["sad", "depressed", "cry", "unhappy", "heartbroken",
                     "feeling down", "lonely", "grief", "melancholy", "blue", "upset", "miserable"],
    "romantic":     ["love", "romantic", "relationship", "date", "crush", "affection",
                     "valentine", "sweet", "partner", "couples", "wedding"],
    "thriller":     ["thrill", "suspense", "mystery", "edge", "intense", "gripping",
                     "nervous", "anxious", "curious", "intriguing"],
    "horror":       ["scary", "fear", "horror", "ghost", "creepy", "terrifying",
                     "nightmare", "dark", "eerie", "frightened", "spooky"],
    "motivational": ["motivation", "inspire", "success", "goal", "achieve", "determined",
                     "driven", "ambitious", "productive", "hustle", "grind"],
    "relaxed":      ["relax", "calm", "peace", "chill", "lazy", "cozy", "comfortable",
                     "unwind", "quiet", "easy", "mellow", "tranquil"],
    "adventure":    ["adventure", "explore", "journey", "travel", "quest", "exciting",
                     "discover", "epic", "wild", "outdoor"],
    "action":       ["action", "fight", "battle", "hero", "chase", "explosion",
                     "power", "strong", "fast", "adrenaline"],
    "documentary":  ["learn", "documentary", "real", "facts", "history", "science",
                     "truth", "knowledge", "education", "informative"],
}


# -------------------------------
# DETECT SINGLE MOOD (backwards compat)
# -------------------------------
def detect_mood(text):
    moods = detect_multi_mood(text)
    return moods[0] if moods else "general"


# -------------------------------
# DETECT MULTIPLE MOODS
# Returns ordered list of detected moods (most prominent first)
# -------------------------------
def detect_multi_mood(text):
    text = text.strip().lower()
    text = re.sub(r"[^\w\s]", " ", text)
    words = text.split()

    scores = defaultdict(int)

    # keyword scoring
    for mood, keywords in MOOD_KEYWORDS.items():
        for kw in keywords:
            if re.search(rf"(?<!\w){re.escape(kw)}(?!\w)", text):
                # multi-word keywords score higher
                scores[mood] += len(kw.split())

    # goal scoring
    for goal_phrase, goal_mood in GOAL_MOOD_MAP.items():
        if goal_phrase in text:
            scores[goal_mood] += 2

    if not scores:
        return ["general"]

    sorted_moods = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    # return top moods with score > 0
    return [m for m, s in sorted_moods if s > 0] or ["general"]


# -------------------------------
# DETECT GOALS FROM TEXT
# -------------------------------
def detect_goals(text):
    text = text.lower()
    found_goals = []
    for goal_phrase in GOAL_MOOD_MAP:
        if goal_phrase in text:
            found_goals.append(goal_phrase)
    return found_goals


# -------------------------------
# GET EMOTION TAGS FOR A MOVIE (based on its genres list)
# -------------------------------
def get_movie_emotion_tags(genres_list):
    tags = set()
    for genre in genres_list:
        for g_key, emotions in GENRE_EMOTION_MAP.items():
            if g_key.lower() in genre.lower() or genre.lower() in g_key.lower():
                tags.update(emotions)
    return list(tags)


# -------------------------------
# GET GENRES FOR MOOD(S)
# -------------------------------
def get_genres_for_moods(moods):
    genres = set()
    for mood in moods:
        genres.update(MOOD_GENRE_MAP.get(mood, []))
    return list(genres)


# -------------------------------
# MOOD DISPLAY LABELS
# -------------------------------
MOOD_LABELS = {
    "happy":        "😊 Happy",
    "sad":          "😢 Sad",
    "romantic":     "💕 Romantic",
    "thriller":     "😬 Thriller",
    "horror":       "😱 Horror",
    "motivational": "💪 Motivational",
    "relaxed":      "😌 Relaxed",
    "adventure":    "🗺️ Adventure",
    "action":       "⚡ Action",
    "documentary":  "📚 Documentary",
    "general":      "🎬 General",
}

ALL_MOODS = list(MOOD_LABELS.keys())