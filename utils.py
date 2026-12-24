def format_movie_output(name, reason):
    return f"{name} → {reason}"


def clean_text(text):
    return text.strip().lower()


def format_score_bar(score, max_score=10):
    """Return a simple text progress bar for a score."""
    filled = int((score / max_score) * 10)
    filled = max(0, min(10, filled))
    return "█" * filled + "░" * (10 - filled)


def get_star_display(rating):
    """Convert numeric rating to star emoji string."""
    full = int(rating)
    half = 1 if (rating - full) >= 0.5 else 0
    empty = 5 - full - half
    return "⭐" * full + "✨" * half + "☆" * empty