import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from collections import Counter
import numpy as np


# -------------------------------
# INSIGHTS
# -------------------------------
def get_user_insights(user_data):
    insights = {}

    insights["total_likes"]     = len(user_data.get("likes", []))
    insights["total_dislikes"]  = len(user_data.get("dislikes", []))
    insights["total_favorites"] = len(user_data.get("favorites", []))
    insights["total_watched"]   = len(user_data.get("watch_history", []))
    insights["total_ratings"]   = len(user_data.get("ratings", {}))

    # FIX: mood_history is a list of dicts like {"mood": "happy", "goals": [], "timestamp": "..."}
    # Extract the "mood" field safely from each entry (skip malformed entries)
    mood_entries = user_data.get("mood_history", [])
    mood_list = []
    for entry in mood_entries:
        if isinstance(entry, dict):
            m = entry.get("mood", "")
            if m and m != "general":       # skip blank / generic
                mood_list.append(m)
        elif isinstance(entry, str) and entry:
            mood_list.append(entry)

    mood_counts = Counter(mood_list)
    insights["mood_distribution"] = dict(mood_counts)
    insights["top_mood"] = mood_counts.most_common(1)[0][0] if mood_counts else "N/A"

    # Genre preference (net score)
    genre_counts    = user_data.get("genre_counts", {})
    disliked_genres = user_data.get("disliked_genres", {})
    all_genres = set(list(genre_counts.keys()) + list(disliked_genres.keys()))
    genre_net  = {g: genre_counts.get(g, 0) - disliked_genres.get(g, 0) for g in all_genres}
    insights["top_genres"]    = sorted(genre_net.items(), key=lambda x: x[1], reverse=True)[:5]
    insights["avoided_genres"]= sorted(genre_net.items(), key=lambda x: x[1])[:3]

    # Watch patterns
    watch_pattern = {"morning": 0, "afternoon": 0, "evening": 0, "night": 0}
    watch_moods   = Counter()
    for w in user_data.get("watch_history", []):
        if not isinstance(w, dict):
            continue
        try:
            hour = int(w["watched_at"].split(" ")[1].split(":")[0])
            if 5 <= hour < 12:
                watch_pattern["morning"] += 1
            elif 12 <= hour < 17:
                watch_pattern["afternoon"] += 1
            elif 17 <= hour < 21:
                watch_pattern["evening"] += 1
            else:
                watch_pattern["night"] += 1
        except Exception:
            pass
        md = w.get("mood_at_time", "")
        if md and md != "unknown":
            watch_moods[md] += 1

    insights["watch_pattern"]     = watch_pattern
    insights["watch_mood_counts"] = dict(watch_moods)

    ratings = user_data.get("ratings", {})
    if ratings:
        insights["avg_rating"] = round(sum(ratings.values()) / len(ratings), 2)
    else:
        insights["avg_rating"] = "N/A"

    return insights


# -------------------------------
# HELPER — safe pie chart (no crash on empty/zero data)
# -------------------------------
def _safe_pie(ax, values, labels, colors, text_color="white"):
    # Filter out zero-value slices which cause matplotlib warnings
    filtered = [(v, l, c) for v, l, c in zip(values, labels, colors) if v > 0]
    if not filtered:
        ax.text(0.5, 0.5, "No data yet", ha='center', va='center',
                color='#64748b', transform=ax.transAxes, fontsize=10)
        return
    vals, lbls, cols = zip(*filtered)
    ax.pie(vals, labels=lbls, autopct='%1.0f%%', colors=cols,
           textprops={'color': text_color, 'fontsize': 8},
           wedgeprops=dict(linewidth=0.5, edgecolor='#0a0a0f'))


# -------------------------------
# FULL ANALYTICS DASHBOARD PLOT
# -------------------------------
def plot_user_activity(user_data):
    insights = get_user_insights(user_data)

    fig = plt.figure(figsize=(14, 10))
    fig.patch.set_facecolor('#0f0f1a')
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.55, wspace=0.42)

    text_color = "white"
    bar_colors = ['#7c3aed', '#06b6d4', '#f59e0b', '#10b981', '#ef4444',
                  '#a855f7', '#0ea5e9', '#84cc16', '#f97316', '#ec4899']

    # ── 1. Overall Activity ──
    ax1 = fig.add_subplot(gs[0, 0])
    labels = ["Likes", "Dislikes", "Favorites", "Watched", "Ratings"]
    values = [
        insights["total_likes"],   insights["total_dislikes"],
        insights["total_favorites"], insights["total_watched"],
        insights["total_ratings"],
    ]
    bars = ax1.bar(labels, values, color=bar_colors[:5])
    ax1.set_title("Overall Activity", color=text_color, fontsize=11, pad=8)
    ax1.set_facecolor('#1a1a2e')
    ax1.tick_params(colors=text_color, labelsize=7)
    ax1.spines[:].set_color('#333355')
    for bar, val in zip(bars, values):
        ax1.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + max(0.05, max(values) * 0.01),
                 str(val), ha='center', color=text_color, fontsize=8)

    # ── 2. Mood Distribution pie ──
    ax2 = fig.add_subplot(gs[0, 1])
    mood_dist = insights.get("mood_distribution", {})
    ax2.set_title("Mood History", color=text_color, fontsize=11, pad=8)
    ax2.set_facecolor('#1a1a2e')
    if mood_dist:
        m_labels = list(mood_dist.keys())
        m_values = list(mood_dist.values())
        m_colors = bar_colors[:len(m_labels)]
        _safe_pie(ax2, m_values, m_labels, m_colors, text_color)
    else:
        ax2.text(0.5, 0.5, "Use mode buttons\nto record moods",
                 ha='center', va='center', color='#64748b',
                 transform=ax2.transAxes, fontsize=9, linespacing=1.6)

    # ── 3. Genre Preferences horizontal bar ──
    ax3 = fig.add_subplot(gs[0, 2])
    top_genres = insights.get("top_genres", [])
    ax3.set_title("Genre Preferences (net)", color=text_color, fontsize=11, pad=8)
    ax3.set_facecolor('#1a1a2e')
    if top_genres:
        g_names = [g for g, _ in top_genres]
        g_vals  = [v for _, v in top_genres]
        g_colors= ['#10b981' if v >= 0 else '#ef4444' for v in g_vals]
        ax3.barh(g_names, g_vals, color=g_colors)
        ax3.tick_params(colors=text_color, labelsize=7)
        ax3.spines[:].set_color('#333355')
        ax3.axvline(0, color='white', linewidth=0.5)
    else:
        ax3.text(0.5, 0.5, "Like/dislike movies\nto see genre data",
                 ha='center', va='center', color='#64748b',
                 transform=ax3.transAxes, fontsize=9, linespacing=1.6)

    # ── 4. Watch Time Pattern donut ──
    ax4 = fig.add_subplot(gs[1, 0])
    pattern = insights.get("watch_pattern", {})
    ax4.set_title("Watch Time Pattern", color=text_color, fontsize=11, pad=8)
    ax4.set_facecolor('#1a1a2e')
    wedge_colors = ['#f59e0b', '#7c3aed', '#06b6d4', '#10b981']
    if any(pattern.values()):
        p_labels = list(pattern.keys())
        p_vals   = list(pattern.values())
        _safe_pie(ax4, p_vals, p_labels, wedge_colors, text_color)
        # make it a donut
        for wedge in ax4.patches:
            wedge.set_width(0.5)
    else:
        ax4.text(0.5, 0.5, "Mark movies as watched\nto see time patterns",
                 ha='center', va='center', color='#64748b',
                 transform=ax4.transAxes, fontsize=9, linespacing=1.6)

    # ── 5. Mood When Watching bar ──
    ax5 = fig.add_subplot(gs[1, 1])
    wm = insights.get("watch_mood_counts", {})
    ax5.set_title("Mood When Watching", color=text_color, fontsize=11, pad=8)
    ax5.set_facecolor('#1a1a2e')
    if wm:
        wm_keys = list(wm.keys())
        wm_vals = list(wm.values())
        ax5.bar(wm_keys, wm_vals, color=bar_colors[:len(wm_keys)])
        ax5.tick_params(colors=text_color, labelsize=7)
        ax5.spines[:].set_color('#333355')
    else:
        ax5.text(0.5, 0.5, "Mark mood when watching\nto see this chart",
                 ha='center', va='center', color='#64748b',
                 transform=ax5.transAxes, fontsize=9, linespacing=1.6)

    # ── 6. Summary text panel ──
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.set_facecolor('#1a1a2e')
    ax6.axis('off')
    ax6.set_title("📊 Summary", color=text_color, fontsize=11, pad=8)

    top_mood   = insights.get("top_mood", "N/A")
    avg_rating = insights.get("avg_rating", "N/A")
    top_g      = insights["top_genres"][0][0]    if insights.get("top_genres")    else "N/A"
    avoided    = insights["avoided_genres"][0][0] if insights.get("avoided_genres") else "N/A"
    mood_sessions = len(user_data.get("mood_history", []))

    summary_text = (
        f"🎭 Fav Mood:      {top_mood}\n\n"
        f"🎬 Fav Genre:     {top_g}\n\n"
        f"⚠️  Skip Genre:   {avoided}\n\n"
        f"⭐ Avg Rating:   {avg_rating}\n\n"
        f"🎞️  Watched:      {insights['total_watched']}\n\n"
        f"🧠 Mood Sessions: {mood_sessions}"
    )
    ax6.text(0.08, 0.90, summary_text, transform=ax6.transAxes,
             color=text_color, fontsize=8.5, va='top', family='monospace',
             linespacing=1.5)

    plt.suptitle("🎬 Your Movie Analytics Dashboard", color=text_color,
                 fontsize=13, fontweight='bold', y=1.01)
    return fig