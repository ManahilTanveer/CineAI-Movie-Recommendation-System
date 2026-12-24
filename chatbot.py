from utils import clean_text
from mood_detector import detect_multi_mood, detect_goals, MOOD_LABELS


def chatbot_response(user_input, recommender):

    text = clean_text(user_input)

    # -------------------------------
    # GREETINGS
    # -------------------------------
    if any(w in text for w in ["hello", "hi", "hey", "sup", "howdy"]):
        return (
            "Hi there! 👋 I'm your smart movie assistant.\n"
            "Ask me things like:\n"
            "• 'Recommend me a horror movie'\n"
            "• 'What is hybrid mode?'\n"
            "• 'I'm feeling sad tonight'\n"
            "• 'Help me use this app'"
        )

    # -------------------------------
    # HELP
    # -------------------------------
    if any(w in text for w in ["help", "how to use", "guide", "tutorial", "what can you do"]):
        return (
            "Here's what you can do:\n\n"
            "🎬 **Movie Based** – Pick a movie → get similar ones\n"
            "🧠 **Mood Based** – Tell us how you feel → mood-matched picks\n"
            "🎯 **Goal Based** – Tell your goal (e.g. 'cheer me up') → goal-matched picks\n"
            "🔥 **Hybrid AI** – Movie + Mood + your profile combined\n"
            "👤 **Personal AI** – Based on your likes/favorites\n"
            "👥 **Collaborative** – Based on your full watch profile\n"
            "📈 **Trending** – Top-rated + popular movies\n\n"
            "You can also rate movies ⭐, mark them watched 👁️, and see analytics 📊."
        )

    # -------------------------------
    # MODE EXPLANATIONS
    # -------------------------------
    if "movie based" in text or "content based" in text:
        return "🎬 **Movie Based** uses TF-IDF + cosine similarity on genre, keywords, cast, and director to find movies with the most similar 'DNA' to your pick."

    if "mood based" in text:
        return "🧠 **Mood Based** maps your mood to genres (e.g. Happy → Comedy, Family) and recommends top-rated movies in those genres."

    if "goal" in text:
        return "🎯 **Goal Based** detects what you want from your text (e.g. 'I want to laugh' → Happy mood) and adjusts recommendations accordingly."

    if "hybrid" in text or "smart" in text:
        return (
            "🔥 **Hybrid (Smart AI)** scores each movie on 5 factors:\n"
            "1. Content similarity to your chosen movie\n"
            "2. Mood match\n"
            "3. Genre preference (from your history)\n"
            "4. Your personal liked/favorited movies\n"
            "5. Weighted IMDb-style rating\n\n"
            "Each factor adds to a total score → top scored movies are shown."
        )

    if "personal" in text or "personal ai" in text:
        return "👤 **Personal AI** builds recommendations from your liked, favorited, and watched movies, with a boost for genres you prefer and a penalty for genres you avoid."

    if "collaborative" in text:
        return "👥 **Collaborative Filtering** aggregates similarity scores across ALL your liked/favorited movies to find movies that fit your whole profile — not just one pick."

    if "trending" in text:
        return "📈 **Trending** uses a Bayesian weighted rating (like IMDb) combining vote average and vote count, plus popularity — so only genuinely great popular movies surface."

    if "weighted" in text or "score" in text or "ranking" in text:
        return (
            "⚖️ **Multi-Factor Ranking**:\n"
            "• Content Similarity × 3\n"
            "• Mood Match × 2\n"
            "• Genre Preference × 1.5\n"
            "• Your personal signals × 2\n"
            "• Bayesian rating × 0.5\n"
            "Scores are summed → highest total wins."
        )

    if "emotion" in text or "emotion tag" in text:
        return "🏷️ **Emotion Tags** are derived from each movie's genres. For example, a Comedy gets tagged ['happy', 'fun', 'lighthearted']. These help match your mood to movies more precisely than genre alone."

    if "feedback" in text or "learning" in text or "improve" in text:
        return "🔄 **Feedback Learning**: Every like, dislike, favorite, and rating updates a weight for that movie and its genres. Future recommendations boost movies/genres you like and suppress ones you dislike — it gets smarter over time."

    # -------------------------------
    # DIRECT MOOD DETECTION IN CHAT
    # -------------------------------
    if any(w in text for w in ["feel", "feeling", "mood", "i am", "i'm", "tonight", "today", "right now"]):
        moods = detect_multi_mood(text)
        goals = detect_goals(text)
        mood_display = " + ".join([MOOD_LABELS.get(m, m) for m in moods])
        response = f"🧠 I detected your mood as: **{mood_display}**\n"
        if goals:
            response += f"🎯 Goals detected: {', '.join(goals)}\n"
        response += "\nTry the **Mood Based** or **Hybrid AI** button to get recommendations for this mood!"
        return response

    # -------------------------------
    # DIRECT MOVIE RECOMMEND REQUEST
    # -------------------------------
    if any(w in text for w in ["recommend", "suggest", "what to watch", "movie for"]):
        moods = detect_multi_mood(text)
        if "general" not in moods:
            mood_display = " + ".join([MOOD_LABELS.get(m, m) for m in moods])
            return f"🎬 For your mood ({mood_display}), use the **Mood Based** button! You can also type your mood in the text box and let the AI detect it automatically."
        return "🎬 Select a movie from the dropdown and hit **Movie Based**, or pick a mood and hit **Mood Based**. For the best results, try **Hybrid AI**!"

    # -------------------------------
    # ERROR / PROBLEM
    # -------------------------------
    if any(w in text for w in ["error", "problem", "crash", "bug", "broken", "not working"]):
        return "⚠️ If something's broken: try refreshing the page, or check the terminal for error messages. Make sure your dataset CSV files are in the `dataset/` folder."

    # -------------------------------
    # ANALYTICS
    # -------------------------------
    if "analytics" in text or "insight" in text or "stats" in text or "history" in text:
        return "📊 Scroll down to the **Analytics Dashboard** to see your mood history, genre preferences, watch patterns, and overall activity — all visualized!"

    # -------------------------------
    # DEFAULT
    # -------------------------------
    return (
        "🤖 I'm not sure about that one. Try asking:\n"
        "• 'What is hybrid mode?'\n"
        "• 'How does feedback learning work?'\n"
        "• 'I feel relaxed tonight'\n"
        "• 'Help me use this app'"
    )