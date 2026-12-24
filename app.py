import streamlit as st
import streamlit.components.v1 as components
from recommendation_engine import MovieRecommender
from mood_detector import (
    detect_multi_mood,
    detect_goals,
    GOAL_MOOD_MAP,
    MOOD_LABELS,
    ALL_MOODS,
)
from user_system import UserSystem
from analytics import get_user_insights, plot_user_activity
from ml_model import PreferenceModel
import matplotlib
matplotlib.use("Agg")

# -------------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------------
st.set_page_config(
    page_title="CineAI – Smart Movie Recommendations",
    layout="wide",
    page_icon="🎬",
    initial_sidebar_state="expanded",
)

# -------------------------------------------------------
# CSS
# -------------------------------------------------------
st.markdown("""
<style>
html, body, [data-testid="stAppViewContainer"] {
    background-color: #0a0a0f !important;
    color: #e2e8f0;
    font-family: 'Inter', sans-serif;
}
[data-testid="stSidebar"] { background: #0f0f1a !important; border-right: 1px solid #1e1e30; }
[data-testid="stSidebar"] * { color: #c4c9d4 !important; }
#MainMenu, footer { visibility: hidden; }
[data-testid="stDecoration"] { display: none; }
.top-nav { display:flex; align-items:center; gap:24px; padding:18px 0 10px 0; border-bottom:1px solid #1e1e30; margin-bottom:28px; }
.nav-logo { font-size:22px; font-weight:800; background:linear-gradient(135deg,#a855f7,#06b6d4); -webkit-background-clip:text; -webkit-text-fill-color:transparent; letter-spacing:-0.5px; }
.nav-tag { font-size:11px; background:#1e1e30; color:#7c8ead; padding:3px 10px; border-radius:20px; border:1px solid #2a2a40; }
.section-title { font-size:18px; font-weight:700; color:#f1f5f9; margin:28px 0 14px 0; display:flex; align-items:center; gap:8px; }
.section-title::after { content:''; flex:1; height:1px; background:linear-gradient(90deg,#2a2a40,transparent); margin-left:12px; }
.stButton > button { background:#13131f !important; color:#c4cfe0 !important; border:1px solid #252538 !important; border-radius:10px !important; font-size:13px !important; font-weight:500 !important; padding:10px 6px !important; transition:all 0.2s ease !important; width:100% !important; }
.stButton > button:hover { background:#1e1e35 !important; border-color:#a855f7 !important; color:#fff !important; transform:translateY(-1px); box-shadow:0 4px 20px rgba(168,85,247,0.2) !important; }
.movie-title { font-size:13px; font-weight:700; color:#f1f5f9; margin:8px 0 4px 0; line-height:1.3; text-align:center; }
.movie-rating { font-size:12px; color:#fbbf24; text-align:center; margin-bottom:3px; }
.badge { display:inline-block; padding:2px 8px; border-radius:20px; font-size:10px; font-weight:600; margin:2px; }
.badge-mood   { background:rgba(168,85,247,0.18); color:#c084fc; border:1px solid rgba(168,85,247,0.3); }
.badge-genre  { background:rgba(6,182,212,0.15);  color:#22d3ee; border:1px solid rgba(6,182,212,0.25); }
.badge-emo    { background:rgba(16,185,129,0.15); color:#34d399; border:1px solid rgba(16,185,129,0.25); }
.badge-hot    { background:rgba(239,68,68,0.18);  color:#f87171; border:1px solid rgba(239,68,68,0.3); }
.info-banner { background:linear-gradient(135deg,rgba(168,85,247,0.1),rgba(6,182,212,0.08)); border:1px solid rgba(168,85,247,0.25); border-radius:12px; padding:12px 18px; margin:12px 0; font-size:13px; color:#c4cfe0; }
.score-bar-wrap { display:flex; align-items:center; gap:8px; font-size:11px; }
.score-bar-bg { flex:1; height:4px; background:#1e1e30; border-radius:2px; overflow:hidden; }
.score-bar-fill { height:100%; border-radius:2px; background:linear-gradient(90deg,#a855f7,#06b6d4); }
.metric-card { background:#13131f; border:1px solid #1e1e30; border-radius:12px; padding:16px; text-align:center; }
.metric-val { font-size:28px; font-weight:800; color:#a855f7; }
.metric-lbl { font-size:11px; color:#64748b; margin-top:2px; }
[data-testid="stExpander"] { background:#13131f !important; border:1px solid #1e1e30 !important; border-radius:10px !important; }
.stSelectbox > div > div { background:#13131f !important; border-color:#252538 !important; color:#c4cfe0 !important; }
[data-testid="stTextInput"] > div > div > input { background:#13131f !important; border-color:#252538 !important; color:#e2e8f0 !important; border-radius:10px !important; }
[data-testid="stTextInput"] > div > div > input:focus { border-color:#a855f7 !important; box-shadow:0 0 0 2px rgba(168,85,247,0.2) !important; }
[data-testid="stImage"] img { border-radius:10px !important; }
hr { border-color:#1e1e30 !important; }
[data-testid="stAlertContainer"] { border-radius:10px !important; font-size:13px !important; }
.movie-list-item { display:flex; align-items:center; gap:8px; padding:6px 0; border-bottom:1px solid #1e1e30; font-size:12px; color:#c4cfe0; }
.movie-list-item:last-child { border-bottom:none; }
/* FLOATING CHATBOT FIX */
iframe[title="st.iframe"] {
    position: fixed !important;
    bottom: 20px !important;
    right: 20px !important;
    width: 340px !important;
    height: 520px !important;
    border: none !important;
    z-index: 999999 !important;
    background: transparent !important;
}
</style>
""", unsafe_allow_html=True)

# -------------------------------------------------------
# SESSION STATE
# -------------------------------------------------------
defaults = {
    "names": [], "posters": [], "reasons": [], "meta": [],
    "current_mood": ["general"], "current_goals": [],
    "current_profile": None,
    "page_index": 0,
    "last_mode": None,
    "pool_titles": [], "pool_reasons": [], "pool_meta": [],
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# -------------------------------------------------------
# LOAD MODELS
# -------------------------------------------------------
@st.cache_resource
def load_recommender():
    r = MovieRecommender()
    r.load_data()
    r.clean_data()
    r.create_similarity()
    return r

@st.cache_resource
def load_ml_model():
    m = PreferenceModel()
    m.train()
    return m

recommender = load_recommender()
ml_model    = load_ml_model()

BATCH_SIZE = 5
POOL_SIZE  = 30
AVATARS    = ["🎬", "🎭", "🍿", "👾", "🦁", "🌙", "🎸", "🚀", "🌊", "🎨"]

# -------------------------------------------------------
# POSTER FETCH
# -------------------------------------------------------
@st.cache_data(show_spinner=False)
def cached_poster(title):
    import requests
    api_key = "51bf9ad47505dfc56764c85aa9eeb4fd"
    url = f"https://api.themoviedb.org/3/search/movie?api_key={api_key}&query={title}"
    try:
        data = requests.get(url, timeout=4).json()
        pp = data['results'][0]['poster_path']
        return "https://image.tmdb.org/t/p/w342/" + pp
    except Exception:
        return "https://via.placeholder.com/200x300?text=No+Image"

def fetch_batch_posters(titles):
    return [cached_poster(t) for t in titles]

# -------------------------------------------------------
# POOL HELPERS
# -------------------------------------------------------
def store_pool(names, reasons, meta):
    st.session_state.pool_titles  = names
    st.session_state.pool_reasons = reasons
    st.session_state.pool_meta    = meta
    st.session_state.page_index   = 0
    _load_batch(0)

def _load_batch(page):
    start = page * BATCH_SIZE
    end   = start + BATCH_SIZE
    titles  = st.session_state.pool_titles[start:end]
    reasons = st.session_state.pool_reasons[start:end]
    meta    = st.session_state.pool_meta[start:end]
    posters = fetch_batch_posters(titles)
    st.session_state.names   = titles
    st.session_state.posters = posters
    st.session_state.reasons = reasons
    st.session_state.meta    = meta

def go_to_page(page):
    st.session_state.page_index = page
    _load_batch(page)

def clear_results():
    for k in ["names","posters","reasons","meta","pool_titles","pool_reasons","pool_meta"]:
        st.session_state[k] = []
    st.session_state.page_index = 0

# -------------------------------------------------------
# RECOMMENDATION WRAPPERS
# -------------------------------------------------------
def _strip(result):
    names, _, reasons, meta = result
    return names, reasons, meta

def get_pool(mode_idx, movie, moods, goals, user_data, n=POOL_SIZE):

    # 0. Movie Based
    if mode_idx == 0:
        return _strip(
            recommender.recommend(
                movie, moods=moods, user_data=user_data, n=n
            )
        )

    # 1. Mood Based - Random Forest or ANN
    elif mode_idx == 1:
        supported_moods = {
            "happy", "sad", "relaxed", "excited",
            "romantic", "motivated", "motivational"
        }

        use_ann = (
            st.session_state.get("recommendation_model") == "ANN"
            and all(mood in supported_moods for mood in moods)
        )

        if use_ann:
            return _strip(
                recommender.recommend_by_mood_ann(
                    moods, user_data=user_data, n=n
                )
            )

        return _strip(
            recommender.recommend_by_mood(
                moods, user_data=user_data, n=n
            )
        )

    # 2. Hybrid AI
    elif mode_idx == 2:
        return _strip(
            recommender.smart_recommend(
                movie, moods, user_data, n=n
            )
        )

    # 3. Personal AI
    elif mode_idx == 3:
        return _strip(
            recommender.recommend_for_user(
                user_data, n=n
            )
        )

    # 4. Trending
    elif mode_idx == 4:
        return _strip(
            recommender.get_trending_movies(
                user_data=user_data, n=n
            )
        )

    # 5. Goal Based - Goal → Mood → ML Recommendation
    elif mode_idx == 5:
        goal_moods = list(dict.fromkeys(
            GOAL_MOOD_MAP[goal]
            for goal in goals
            if goal in GOAL_MOOD_MAP
        ))

        if not goal_moods:
            goal_moods = moods

        supported_moods = {
            "happy", "sad", "relaxed", "excited",
            "romantic", "motivated", "motivational"
        }

        use_ann = (
            st.session_state.get("recommendation_model") == "ANN"
            and all(mood in supported_moods for mood in goal_moods)
        )

        if use_ann:
            return _strip(
                recommender.recommend_by_mood_ann(
                    goal_moods, user_data=user_data, n=n
                )
            )

        return _strip(
            recommender.recommend_by_mood(
                goal_moods, user_data=user_data, n=n
            )
        )

    return [], [], []

# -------------------------------------------------------
# FLOATING CHATBOT — uses st.html with unsafe_allow_javascript
# This inserts directly into the Streamlit DOM (no iframe!)
# so position:fixed works perfectly relative to the browser viewport
# -------------------------------------------------------
def render_chatbot(profile_name):
    pname = profile_name.replace("'", "\\'").replace('"', '&quot;').replace("<", "").replace(">", "")

    chatbot_html = r"""<!DOCTYPE html>
<html>
<head>
<style>
* { margin:0; padding:0; box-sizing:border-box; }
body { background:transparent; overflow:hidden; }

#cineai-bubble {
    position: fixed;
    bottom: 16px;
    right: 16px;
    width: 54px; height: 54px;
    border-radius: 50%;
    background: linear-gradient(135deg, #a855f7, #06b6d4);
    border: none; cursor: pointer;
    z-index: 999999;
    display: flex; align-items: center; justify-content: center;
    box-shadow: 0 4px 20px rgba(168,85,247,0.65);
    font-size: 24px;
    transition: transform 0.2s;
}
#cineai-bubble:hover { transform: scale(1.1); }

#cineai-panel {
    position: fixed;
    bottom: 80px;
    right: 16px;
    width: 300px; height: 420px;
    background: #13131f;
    border: 1px solid #2a2a40;
    border-radius: 16px;
    z-index: 999998;
    display: none;
    flex-direction: column;
    box-shadow: 0 20px 60px rgba(0,0,0,0.85);
    overflow: hidden;
    font-family: Inter, sans-serif;
}
#cineai-panel.open { display: flex; }

#cineai-hdr {
    background: linear-gradient(135deg,rgba(168,85,247,0.28),rgba(6,182,212,0.14));
    border-bottom: 1px solid #1e1e30;
    padding: 10px 12px;
    display: flex; align-items: center; gap: 8px; flex-shrink: 0;
}
.cdot { width:7px;height:7px;border-radius:50%;background:#10b981;flex-shrink:0; }

#cineai-msgs {
    flex:1; overflow-y:auto; padding:10px;
    display:flex; flex-direction:column; gap:7px;
}
.cbwrap { display:flex; flex-direction:column; }
.cuwrap { display:flex; flex-direction:column; align-items:flex-end; }
.clbl { font-size:9px; color:#4a5568; margin-bottom:2px; }
.cbmsg {
    background:#1a1a2e; border:1px solid #1e1e30;
    border-radius:10px 10px 10px 3px;
    padding:8px 11px; font-size:11px; color:#c4cfe0;
    max-width:93%; line-height:1.5; word-wrap:break-word;
}
.cumsg {
    background:rgba(168,85,247,0.17); border:1px solid rgba(168,85,247,0.28);
    border-radius:10px 10px 3px 10px;
    padding:8px 11px; font-size:11px; color:#e2e8f0;
    max-width:93%; line-height:1.5; word-wrap:break-word;
}

#cineai-chips {
    display:flex; flex-wrap:wrap; gap:4px;
    padding:0 10px 8px; flex-shrink:0;
}
.cchip {
    background:#1a1a2e; border:1px solid #252538; border-radius:14px;
    padding:3px 8px; font-size:9px; color:#a855f7;
    cursor:pointer; white-space:nowrap;
}
.cchip:hover { background:rgba(168,85,247,0.18); }

#cineai-irow {
    border-top:1px solid #1e1e30; padding:8px 10px;
    display:flex; gap:6px; align-items:center;
    flex-shrink:0; background:#0f0f1a;
}
#cineai-inp {
    flex:1; background:#0a0a0f; border:1px solid #252538;
    border-radius:14px; padding:6px 12px; color:#e2e8f0;
    font-size:11px; outline:none;
}
#cineai-inp:focus { border-color:#a855f7; }
#cineai-sbtn {
    width:28px; height:28px; border-radius:50%;
    background:linear-gradient(135deg,#a855f7,#06b6d4);
    border:none; cursor:pointer; color:white; font-size:13px;
    display:flex; align-items:center; justify-content:center; flex-shrink:0;
}
</style>
</head>
<body>

<div id="cineai-bubble" onclick="tog()">💬</div>

<div id="cineai-panel">
    <div id="cineai-hdr">
        <div class="cdot"></div>
        <div>
            <div style="font-size:12px;font-weight:700;color:#f1f5f9;">🎬 CineAI Assistant</div>
            <div style="font-size:9px;color:#64748b;">Always here to help!</div>
        </div>
        <button onclick="tog()" style="margin-left:auto;background:none;border:none;color:#64748b;cursor:pointer;font-size:15px;">✕</button>
    </div>
    <div id="cineai-msgs">
        <div class="cbwrap">
            <div class="clbl">🤖 CineAI</div>
            <div class="cbmsg">Hey <b>PNAME</b>! 👋 I'm your movie assistant.<br><br>Try asking:<br>• <i>What is Hybrid AI?</i><br>• <i>I feel relaxed tonight</i><br>• <i>Help me use this app</i></div>
        </div>
    </div>
    <div id="cineai-chips">
        <span class="cchip" onclick="qk('What is Hybrid AI?')">🔥 Hybrid AI</span>
        <span class="cchip" onclick="qk('How does mood work?')">🧠 Mood</span>
        <span class="cchip" onclick="qk('Help me use this app')">❓ Help</span>
        <span class="cchip" onclick="qk('I feel relaxed tonight')">😌 Relaxed</span>
        <span class="cchip" onclick="qk('What is Personal AI?')">👤 Personal AI</span>
    </div>
    <div id="cineai-irow">
        <input id="cineai-inp" type="text" placeholder="Ask about movies, moods…" />
        <button id="cineai-sbtn" onclick="snd()">➤</button>
    </div>
</div>

<script>
var isOpen = false;

function tog() {
    isOpen = !isOpen;
    document.getElementById('cineai-panel').className = isOpen ? 'open' : '';
    document.getElementById('cineai-bubble').innerHTML = isOpen ? '✕' : '💬';
    if (isOpen) setTimeout(function(){ document.getElementById('cineai-inp').focus(); }, 60);
}

document.getElementById('cineai-inp').addEventListener('keydown', function(e){
    if (e.key === 'Enter') snd();
});

function addMsg(who, text) {
    var m = document.getElementById('cineai-msgs');
    var w = document.createElement('div'); w.className = who==='u' ? 'cuwrap' : 'cbwrap';
    var l = document.createElement('div'); l.className = 'clbl'; l.textContent = who==='u' ? 'You' : '🤖 CineAI';
    var b = document.createElement('div'); b.className = who==='u' ? 'cumsg' : 'cbmsg';
    b.innerHTML = text.replace(/\\n/g,'<br>').replace(/\\*\\*(.*?)\\*\\*/g,'<b>$1</b>');
    w.appendChild(l); w.appendChild(b); m.appendChild(w);
    setTimeout(function(){ m.scrollTop = m.scrollHeight; }, 30);
}


function bot(t) {

    if (/hello|\bhi\b|hey|sup|howdy/.test(t))
        return "Hi there! 👋 I'm your smart movie assistant.\nAsk me things like:\n• 'What is Hybrid AI?'\n• 'Explain Random Forest'\n• 'I feel sad tonight'\n• 'Help me use this app'";

    if (/\bhelp\b|how to use|guide|tutorial/.test(t))
        return "🎬 **Movie Based** – TF-IDF + cosine similarity\n🧠 **Mood Based** – Random Forest or ANN mood classification\n🎯 **Goal Based** – goal detection → mood mapping → ML recommendations\n🔥 **Hybrid AI** – combines multiple recommendation signals\n👤 **Personal AI** – watch history, preferences and movie clusters\n📈 **Trending** – predicted movie popularity\n\nRate ⭐, mark watched 👁️, and explore analytics 📊";

    if (/movie based|content based/.test(t))
        return "🎬 **Movie Based** uses TF-IDF and cosine similarity to compare movie information such as genres, keywords, cast and director. It recommends movies with similar content to your selected movie.";

    if (/mood based|random forest|ann|neural network/.test(t))
        return "🧠 **Mood Based** uses trained multi-label machine learning classifiers. You can choose between:\n\n• **Random Forest** – our primary mood classification model.\n• **ANN** – our Artificial Neural Network alternative.\n\nBoth models predict probabilities for six moods: Happy, Sad, Relaxed, Excited, Romantic and Motivated.";

    if (/\bgoal\b|goal based/.test(t))
        return "🎯 **Goal Based** first identifies your goal using keyword-based text detection. It maps recognized goals to moods, then uses the selected ML mood classifier (Random Forest or ANN) to recommend movies. Unsupported ANN moods fall back to Random Forest.";

    if (/hybrid|smart/.test(t))
        return "🔥 **Hybrid AI** combines multiple recommendation signals:\n\n1. Movie content similarity\n2. Random Forest mood probability\n3. Predicted popularity from the regression model\n4. K-Means movie cluster similarity\n5. Personal preference signals\n\nThese signals are combined to rank recommendations.";

    if (/personal/.test(t))
        return "👤 **Personal AI** uses your liked and favorited movies, watch history, preferred and disliked genres, content similarity, K-Means cluster overlap and predicted popularity to personalize recommendations.";

    if (/trending|popularity/.test(t))
        return "📈 **Trending** uses our trained popularity regression model to estimate movie popularity and rank recommendations. These are model predictions based on the available dataset, not live popularity measurements.";

    if (/k.?means|cluster|clustering/.test(t))
        return "🔍 **K-Means Clustering** groups movies with similar feature patterns. CineAI uses these movie clusters as an additional similarity signal in its personalized and hybrid recommendation modes.";

    if (/weighted|score|ranking/.test(t))
        return "⚖️ CineAI combines different signals depending on the recommendation mode. These include content similarity, mood probabilities, predicted popularity, cluster similarity and personal preferences.";

    if (/emotion|mood classifier|mood classification/.test(t))
        return "🏷️ CineAI's trained mood classifiers predict six moods: Happy, Sad, Relaxed, Excited, Romantic and Motivated. Goal detection is a separate keyword-based step that maps goals to moods.";

    if (/feedback|learning|improve/.test(t))
        return "🔄 Your likes, favorites, ratings and watch history contribute to your user preference profile. Personal AI uses these signals to personalize recommendations.";

    if (/feel|feeling|\bmood\b|tonight|today|right now/.test(t)) {

        if (/relax|calm|chill|peace|cozy/.test(t))
            return "😌 You may be looking for a **Relaxed** mood. Choose Relaxed in the sidebar or describe your mood in the text field, then select **Mood Based**.";

        if (/happy|excited|joy|great|fun/.test(t))
            return "😊 You may be looking for a **Happy** or **Excited** mood. Choose your mood in the sidebar and select **Mood Based**.";

        if (/sad|depress|cry|lonely|feeling down/.test(t))
            return "😢 You may be looking for a **Sad** mood. Choose Sad in the sidebar, then select **Mood Based**.";

        if (/romantic|love|date/.test(t))
            return "💕 You may be looking for a **Romantic** mood. Choose Romantic in the sidebar and select **Mood Based**.";

        if (/motivat|inspir|success/.test(t))
            return "💪 You may be looking for a **Motivated** mood. Choose Motivated in the sidebar and select **Mood Based**.";

        return "🧠 Describe your mood more — for example, 'I feel relaxed' or 'I want to feel happy'.";

    }

    if (/recommend|suggest|what to watch|movie for/.test(t))
        return "🎬 Pick a movie from the dropdown and select **Movie Based**, choose a mood for **Mood Based**, or try **Hybrid AI** for combined recommendations.";

    if (/see more|next|more movies/.test(t))
        return "➡️ Use the **Next batch** button above the movie cards!";

    if (/error|problem|crash|bug|broken|not working/.test(t))
        return "⚠️ Try refreshing the page. Check the terminal for error messages and make sure the required dataset CSV files and trained model files are available.";

    if (/analytics|insight|stats|history/.test(t))
        return "📊 Scroll down to the **Analytics Dashboard** to explore your watch history, mood history, genre preferences and other insights.";

    return "🤖 Try asking:\n• 'What is Hybrid AI?'\n• 'Explain Random Forest'\n• 'What is K-Means?'\n• 'How does Personal AI work?'\n• 'I feel relaxed tonight'\n• 'Help me use this app'";

}


function qk(text) {
    addMsg('u', text);
    setTimeout(function(){ addMsg('b', bot(text.toLowerCase())); }, 280);
}

function snd() {
    var inp = document.getElementById('cineai-inp');
    var text = inp.value.trim();
    if (!text) return;
    inp.value = '';
    addMsg('u', text);
    setTimeout(function(){ addMsg('b', bot(text.toLowerCase())); }, 300);
}
</script>
</body>
</html>""".replace("PNAME", pname)

    components.html(chatbot_html, height=520, scrolling=False)

# -------------------------------------------------------
# NETFLIX LOGIN PAGE
# -------------------------------------------------------
def show_profile_screen():
    us_base = UserSystem()
    profiles = us_base.get_all_profiles()

    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Inter:wght@300;400;600;700&display=swap');
    [data-testid="stAppViewContainer"] {
        background: radial-gradient(ellipse at 20% 50%, #1a0533 0%, #0a0a0f 50%, #001a33 100%) !important;
    }
    [data-testid="stSidebar"] { display: none !important; }
    .login-logo {
        font-family: 'Bebas Neue', cursive;
        font-size: 72px; letter-spacing: 4px;
        background: linear-gradient(135deg, #a855f7 0%, #06b6d4 50%, #a855f7 100%);
        background-size: 200% auto;
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        animation: shimmer 3s linear infinite; line-height: 1;
    }
    @keyframes shimmer { 0% { background-position: 0% center; } 100% { background-position: 200% center; } }
    .profile-tile {
        background: linear-gradient(145deg, #13131f, #1a1a2e);
        border: 2px solid #1e1e30; border-radius: 16px;
        padding: 24px 12px 18px; text-align: center;
        transition: all 0.25s cubic-bezier(0.4,0,0.2,1);
        position: relative; overflow: hidden;
    }
    .profile-tile::before {
        content: ''; position: absolute; top: 0; left: 0; right: 0; height: 2px;
        background: linear-gradient(90deg, #a855f7, #06b6d4); opacity: 0; transition: opacity 0.25s;
    }
    .profile-tile:hover { border-color: #a855f7; transform: translateY(-6px); box-shadow: 0 20px 50px rgba(168,85,247,0.25); }
    .profile-tile:hover::before { opacity: 1; }
    .p-avatar { font-size: 52px; margin-bottom: 10px; line-height: 1; }
    .p-name { font-size: 14px; font-weight: 700; color: #f1f5f9; }
    .p-stats { font-size: 10px; color: #4a5568; margin-top: 4px; }
    .create-section {
        background: linear-gradient(135deg, rgba(168,85,247,0.06), rgba(6,182,212,0.04));
        border: 1px solid rgba(168,85,247,0.2); border-radius: 16px; padding: 28px 32px; margin-top: 16px;
    }
    </style>

    <div style="text-align:center;padding:48px 0 32px;">
        <div class="login-logo">🎬 CINEAI</div>
        <div style="font-size:15px;color:#64748b;letter-spacing:3px;text-transform:uppercase;font-weight:300;margin:8px 0;">Your personal cinema · Powered by AI</div>
        <div style="font-size:13px;color:#3d4a5c;">5,000+ movies · mood detection · personalized for you</div>
    </div>

    <div style="font-size:22px;font-weight:700;color:#e2e8f0;text-align:center;margin:0 0 32px;">Who's watching?</div>
    """, unsafe_allow_html=True)

    if profiles:
        cols_count = min(len(profiles), 5)
        grid_cols = st.columns(cols_count, gap="large")
        for i, name in enumerate(profiles):
            with grid_cols[i % cols_count]:
                us_base.switch_profile(name)
                d       = us_base.load_data()
                av      = d.get("avatar", "🎬")
                watched = len(d.get("watch_history", []))
                liked   = len(d.get("likes", []))
                st.markdown(f"""
                <div class="profile-tile">
                    <div class="p-avatar">{av}</div>
                    <div class="p-name">{name}</div>
                    <div class="p-stats">👁️ {watched} watched · 👍 {liked} liked</div>
                </div>
                """, unsafe_allow_html=True)
                if st.button("▶ Enter", key=f"sel_{name}", use_container_width=True):
                    clear_results()
                    st.session_state.current_profile = name
                    st.rerun()

    st.markdown("<br/>", unsafe_allow_html=True)
    st.markdown('<div class="create-section">', unsafe_allow_html=True)
    st.markdown('<div style="font-size:16px;font-weight:700;color:#a855f7;margin-bottom:16px;text-align:center;">✨ Add New Profile</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns([1, 2, 1])
    with c2:
        new_name      = st.text_input("", placeholder="Enter your name…", key="new_profile_name")
        avatar_choice = st.selectbox("Choose your avatar", AVATARS, key="avatar_sel")
        if st.button("🎬 Create & Enter", use_container_width=True, key="create_profile_btn"):
            if new_name.strip():
                us_base.create_profile(new_name.strip(), avatar=avatar_choice)
                clear_results()
                st.session_state.current_profile = new_name.strip()
                st.rerun()
            else:
                st.warning("Please enter a name.")
    st.markdown('</div>', unsafe_allow_html=True)

    if profiles:
        with st.expander("🗑️ Manage / Delete Profiles"):
            del_choice = st.selectbox("Select profile to delete", profiles, key="del_profile")
            if st.button("Delete Profile", key="del_btn"):
                us_base.delete_profile(del_choice)
                st.success(f"Deleted {del_choice}")
                st.rerun()

# -------------------------------------------------------
# SHOW LOGIN IF NO PROFILE
# -------------------------------------------------------
if not st.session_state.current_profile:
    show_profile_screen()
    st.stop()

# -------------------------------------------------------
# ACTIVE USER SYSTEM
# -------------------------------------------------------
user_system = UserSystem(profile_name=st.session_state.current_profile)

# Restore sidebar after leaving profile selection screen
st.markdown("""
<style>
section[data-testid="stSidebar"] {
    display: flex !important;
    visibility: visible !important;
}
</style>
""", unsafe_allow_html=True)

# -------------------------------------------------------
# SIDEBAR
# -------------------------------------------------------
with st.sidebar:
    profile_data   = user_system.load_data()
    profile_avatar = profile_data.get("avatar", "🎬")
    st.markdown(f"""
    <div style="display:flex;align-items:center;gap:10px;padding:8px;
         background:#13131f;border-radius:10px;border:1px solid #1e1e30;margin-bottom:12px;">
        <div style="font-size:28px;">{profile_avatar}</div>
        <div>
            <div style="font-weight:700;color:#f1f5f9;font-size:14px;">{st.session_state.current_profile}</div>
            <div style="font-size:10px;color:#64748b;">Active profile</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if st.button("🔄 Switch Profile", use_container_width=True):
        clear_results()
        st.session_state.current_profile = None
        st.rerun()

    st.markdown("---")
    st.markdown('<div style="font-size:18px;font-weight:800;color:#a855f7;">🎬 CineAI</div>', unsafe_allow_html=True)
    st.markdown("---")

    st.markdown("#### 🧠 Your Mood")
    user_text = st.text_input(
        "Describe how you feel:",
        placeholder="e.g. feeling adventurous tonight…",
        label_visibility="collapsed",
    )

    st.markdown('<div style="font-size:12px;color:#7c8ead;margin:8px 0 4px;">Or pick mood(s):</div>', unsafe_allow_html=True)
    selected_moods = []
    mood_keys = [m for m in ALL_MOODS if m != "general"]
    cb_cols = st.columns(2)
    for i, mk in enumerate(mood_keys):
        with cb_cols[i % 2]:
            if st.checkbox(MOOD_LABELS[mk], key=f"cb_{mk}"):
                selected_moods.append(mk)

    detected_from_text, detected_goals = [], []
    if user_text.strip():
        detected_from_text = detect_multi_mood(user_text)
        detected_goals     = detect_goals(user_text)

    def resolve_moods():
        if detected_from_text and detected_from_text != ["general"]:
            return detected_from_text
        if selected_moods:
            return selected_moods
        return ["general"]

    active_moods = resolve_moods()
    st.session_state.current_mood  = active_moods
    st.session_state.current_goals = detected_goals

    st.markdown("#### Recommendation Model")

    recommendation_model = st.radio(
        "Choose your ML model:",
        ["Random Forest", "ANN"],
        index=0,
        key="recommendation_model"
    )

    mood_pills = " ".join([f'<span class="badge badge-mood">{MOOD_LABELS.get(m,m)}</span>' for m in active_moods])
    st.markdown(f'<div style="margin:8px 0;">Active: {mood_pills}</div>', unsafe_allow_html=True)
    if detected_goals:
        st.markdown(f'<div style="font-size:11px;color:#7c8ead;">Goals: {", ".join(detected_goals)}</div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### 📊 Your Stats")
    sidebar_data = user_system.get_user_data()
    mc1, mc2 = st.columns(2)
    with mc1:
        st.markdown(f'<div class="metric-card"><div class="metric-val">{len(sidebar_data["likes"])}</div><div class="metric-lbl">Likes</div></div>', unsafe_allow_html=True)
    with mc2:
        st.markdown(f'<div class="metric-card"><div class="metric-val">{len(sidebar_data["favorites"])}</div><div class="metric-lbl">Favs</div></div>', unsafe_allow_html=True)
    mc3, mc4 = st.columns(2)
    with mc3:
        wh = sidebar_data.get("watch_history", [])
        st.markdown(f'<div class="metric-card"><div class="metric-val">{len(wh)}</div><div class="metric-lbl">Watched</div></div>', unsafe_allow_html=True)
    with mc4:
        st.markdown(f'<div class="metric-card"><div class="metric-val">{len(sidebar_data.get("ratings",{}))}</div><div class="metric-lbl">Rated</div></div>', unsafe_allow_html=True)

    pref = user_system.get_preferred_genres(3)
    if pref:
        st.markdown(f'<div style="margin-top:10px;font-size:11px;color:#7c8ead;">Fav genres: {", ".join(pref)}</div>', unsafe_allow_html=True)

    st.markdown("")
    if st.button("🗑️ Reset My Data", use_container_width=True):
        user_system.reset_data()
        clear_results()
        st.rerun()

# -------------------------------------------------------
# TOP NAV
# -------------------------------------------------------
st.markdown(f"""
<div class="top-nav">
  <div class="nav-logo">🎬 CineAI</div>
  <span class="nav-tag">AI-Powered</span>
  <span class="nav-tag">Multi-Mood</span>
  <span class="nav-tag">Personalised</span>
  <span style="margin-left:auto;font-size:13px;color:#7c8ead;">{profile_avatar} {st.session_state.current_profile}</span>
</div>
""", unsafe_allow_html=True)

# -------------------------------------------------------
# MOVIE SELECTOR
# -------------------------------------------------------
movie_list     = recommender.movies['title'].values
selected_movie = st.selectbox("🎥 Reference Movie", movie_list, index=0,
                               label_visibility="collapsed",
                               help="Used by Movie Based and Hybrid AI modes")

info = recommender.get_movie_info(selected_movie)
if info:
    genre_badges = "".join([f'<span class="badge badge-genre">{g}</span>' for g in info['genres'][:4]])
    emo_badges   = "".join([f'<span class="badge badge-emo">{e}</span>'   for e in info['emotion_tags'][:4]])
    st.markdown(f"""
    <div class="info-banner">
      <b style="font-size:15px;">{info['title']}</b>
      &nbsp;&nbsp;⭐ <b>{info['vote_average']}</b>/10
      &nbsp;&nbsp;🔥 <b>{info['popularity']:.0f}</b> pop
      &nbsp;&nbsp;🗳️ <b>{info['vote_count']:,}</b> votes
      <br/><div style="margin-top:6px;">{genre_badges} {emo_badges}</div>
    </div>""", unsafe_allow_html=True)

# -------------------------------------------------------
# MODE BUTTONS
# -------------------------------------------------------
st.markdown('<div class="section-title">🎮 Recommendation Mode</div>', unsafe_allow_html=True)

mode_labels = [
    ("🎬", "Movie\nBased"),
    ("🧠", "Mood\nBased"),
    ("🔥", "Hybrid\nAI"),
    ("👤", "Personal\nAI"),
    ("📈", "Trending"),
    ("🎯", "Goal\nBased"),
]
btn_cols  = st.columns(6)
triggered = [False] * 6
for i, (icon, label) in enumerate(mode_labels):
    with btn_cols[i]:
        triggered[i] = st.button(f"{icon}\n{label}", key=f"mode_{i}", use_container_width=True)

# -------------------------------------------------------
# RUN MODE
# -------------------------------------------------------
user_data_now = user_system.get_user_data()
moods_now     = st.session_state.current_mood
goals_now     = st.session_state.current_goals

for i, trig in enumerate(triggered):
    if not trig:
        continue
    if i == 0:
        user_system.add_to_history(selected_movie)
        user_system.add_mood_entry(moods_now[0] if moods_now else "general", goals=goals_now)
    elif i in [1, 5]:
        user_system.add_mood_entry(moods_now[0] if moods_now else "general", goals=goals_now)
    elif i == 2:
        user_system.add_to_history(selected_movie)
        user_system.add_mood_entry(moods_now[0] if moods_now else "general", goals=goals_now)
    elif i == 3:
        user_system.add_mood_entry(moods_now[0] if moods_now else "general", goals=goals_now)
    elif i == 4:
        user_system.add_mood_entry(moods_now[0] if moods_now else "general", goals=goals_now)

    if i == 5 and not goals_now and not user_text.strip():
        st.warning("Add a goal in the sidebar (e.g. 'I want to laugh and chill')")
    else:
        with st.spinner("Finding movies for you…"):
            names, reasons, meta = get_pool(i, selected_movie, moods_now, goals_now, user_data_now, n=POOL_SIZE)
        st.session_state.last_mode = i
        store_pool(names, reasons, meta)

active_mode_idx = next((i for i, t in enumerate(triggered) if t), None)
if active_mode_idx is not None:
    mode_name = mode_labels[active_mode_idx][1].replace("\n", " ")
    mood_pill = " + ".join([MOOD_LABELS.get(m, m) for m in moods_now])
    st.markdown(f'<div class="info-banner">Mode: <b>{mode_name}</b> &nbsp;|&nbsp; Mood: <b>{mood_pill}</b>{(" &nbsp;|&nbsp; Goals: <b>" + ", ".join(goals_now) + "</b>") if goals_now else ""} &nbsp;|&nbsp; Showing up to <b>30 movies</b> in batches of 5</div>', unsafe_allow_html=True)

# -------------------------------------------------------
# RESULTS + PAGINATION
# -------------------------------------------------------
if st.session_state.names:
    st.markdown('<div class="section-title">🎯 Recommended For You</div>', unsafe_allow_html=True)

    pool_len    = len(st.session_state.pool_titles)
    total_pages = max(1, (pool_len + BATCH_SIZE - 1) // BATCH_SIZE)
    cur_page    = st.session_state.page_index

    if total_pages > 1:
        pa, pb, pc = st.columns([2, 5, 2])
        with pa:
            if st.button("⬅️  Prev batch", disabled=(cur_page == 0), key="prev_top", use_container_width=True):
                go_to_page(cur_page - 1)
                st.rerun()
        with pb:
            st.markdown(
                f'<div style="text-align:center;color:#7c8ead;font-size:13px;padding-top:8px;">'
                f'Batch {cur_page+1} of {total_pages} &nbsp;·&nbsp; {pool_len} total results &nbsp;·&nbsp;'
                f'<span style="color:#64748b;font-size:11px;">Don\'t like these? hit Next ➡️</span></div>',
                unsafe_allow_html=True
            )
        with pc:
            if st.button("Next batch  ➡️", disabled=(cur_page >= total_pages - 1), key="next_top", use_container_width=True):
                go_to_page(cur_page + 1)
                st.rerun()

    card_cols = st.columns(len(st.session_state.names))
    for i, title in enumerate(st.session_state.names):
        m = st.session_state.meta[i] if i < len(st.session_state.meta) else {}
        with card_cols[i]:
            st.image(st.session_state.posters[i], use_container_width=True)
            rating = m.get("vote_average", 0)
            pop    = m.get("popularity", 0)
            score  = m.get("score", 0)
            genres = m.get("genres", [])
            emos   = m.get("emotion_tags", [])

            st.markdown(f'<div class="movie-title">{title}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="movie-rating">⭐ {rating}/10 &nbsp; 🔥 {pop:.0f}</div>', unsafe_allow_html=True)
            if genres:
                g_pills = " ".join([f'<span class="badge badge-genre">{g}</span>' for g in genres[:2]])
                st.markdown(f'<div style="text-align:center;margin-bottom:3px;">{g_pills}</div>', unsafe_allow_html=True)
            if emos:
                e_pills = " ".join([f'<span class="badge badge-emo">{e}</span>' for e in emos[:3]])
                st.markdown(f'<div style="text-align:center;margin-bottom:5px;">{e_pills}</div>', unsafe_allow_html=True)
            if score:
                pct = min(int((score / 15) * 100), 100)
                st.markdown(f'<div class="score-bar-wrap"><span style="color:#7c8ead;font-size:10px;">Score</span><div class="score-bar-bg"><div class="score-bar-fill" style="width:{pct}%"></div></div><span style="color:#a855f7;font-size:10px;font-weight:700;">{score:.1f}</span></div>', unsafe_allow_html=True)

            with st.expander("💡 Why?"):
                st.caption(st.session_state.reasons[i])

            user_rating = st.select_slider("Rate", [1,2,3,4,5], value=3,
                                            key=f"sl_{cur_page}_{i}_{title}",
                                            label_visibility="collapsed")
            if st.button("⭐ Rate", key=f"rate_{cur_page}_{i}_{title}", use_container_width=True):
                user_system.rate_movie(title, user_rating, genres=genres)
                st.success(f"{user_rating}⭐ saved")
                st.rerun()

            if st.button("👁️ Watched", key=f"wt_{cur_page}_{i}_{title}", use_container_width=True):
                mood_now = moods_now[0] if moods_now else "unknown"
                user_system.add_to_watch_history(title, genres=genres, mood=mood_now)
                user_system.add_to_history(title)
                st.success("Marked!")
                st.rerun()

            a1, a2, a3 = st.columns(3)
            with a1:
                if st.button("👍", key=f"lk_{cur_page}_{i}_{title}", use_container_width=True):
                    user_system.like_movie(title, genres=genres)
                    st.rerun()
            with a2:
                if st.button("👎", key=f"dk_{cur_page}_{i}_{title}", use_container_width=True):
                    user_system.dislike_movie(title, genres=genres)
                    st.rerun()
            with a3:
                if st.button("❤️", key=f"fv_{cur_page}_{i}_{title}", use_container_width=True):
                    user_system.add_to_favorites(title, genres=genres)
                    st.rerun()


# -------------------------------------------------------
# LIKED / DISLIKED / FAVORITES PANEL
# -------------------------------------------------------
st.markdown('<div class="section-title">🎬 Your Movie Lists</div>', unsafe_allow_html=True)

lists_data = user_system.get_user_data()
favs_list    = lists_data.get("favorites", [])
likes_list   = lists_data.get("likes", [])
dislikes_list= lists_data.get("dislikes", [])
ratings_dict = lists_data.get("ratings", {})

lc1, lc2, lc3, lc4 = st.columns(4)

def movie_list_html(items, icon, color, limit=10):
    if not items:
        return f'<div style="color:#4a5568;font-size:12px;padding:8px 0;">Nothing here yet.</div>'
    rows = ""
    for m in reversed(items[-limit:]):
        rows += f'<div class="movie-list-item"><span style="font-size:14px;">{icon}</span><span style="color:{color};">{m}</span></div>'
    return rows

with lc1:
    st.markdown(f'<div style="font-size:13px;font-weight:700;color:#f1f5f9;margin-bottom:8px;">❤️ Favorites <span style="background:#7c3aed;color:white;border-radius:20px;padding:1px 8px;font-size:10px;margin-left:4px;">{len(favs_list)}</span></div>', unsafe_allow_html=True)
    st.markdown(f'<div style="background:#13131f;border:1px solid #1e1e30;border-radius:12px;padding:10px 14px;max-height:220px;overflow-y:auto;">{movie_list_html(favs_list, "❤️", "#c084fc")}</div>', unsafe_allow_html=True)

with lc2:
    st.markdown(f'<div style="font-size:13px;font-weight:700;color:#f1f5f9;margin-bottom:8px;">👍 Liked <span style="background:#0e7490;color:white;border-radius:20px;padding:1px 8px;font-size:10px;margin-left:4px;">{len(likes_list)}</span></div>', unsafe_allow_html=True)
    st.markdown(f'<div style="background:#13131f;border:1px solid #1e1e30;border-radius:12px;padding:10px 14px;max-height:220px;overflow-y:auto;">{movie_list_html(likes_list, "👍", "#22d3ee")}</div>', unsafe_allow_html=True)

with lc3:
    st.markdown(f'<div style="font-size:13px;font-weight:700;color:#f1f5f9;margin-bottom:8px;">👎 Disliked <span style="background:#7f1d1d;color:white;border-radius:20px;padding:1px 8px;font-size:10px;margin-left:4px;">{len(dislikes_list)}</span></div>', unsafe_allow_html=True)
    st.markdown(f'<div style="background:#13131f;border:1px solid #1e1e30;border-radius:12px;padding:10px 14px;max-height:220px;overflow-y:auto;">{movie_list_html(dislikes_list, "👎", "#f87171")}</div>', unsafe_allow_html=True)

with lc4:
    st.markdown(f'<div style="font-size:13px;font-weight:700;color:#f1f5f9;margin-bottom:8px;">⭐ Rated <span style="background:#78350f;color:white;border-radius:20px;padding:1px 8px;font-size:10px;margin-left:4px;">{len(ratings_dict)}</span></div>', unsafe_allow_html=True)
    if ratings_dict:
        rows = ""
        for title_r, rat_r in list(reversed(list(ratings_dict.items())))[:10]:
            stars = "⭐" * rat_r + "☆" * (5 - rat_r)
            short = title_r[:20] + ("…" if len(title_r) > 20 else "")
            rows += f'<div class="movie-list-item"><span style="font-size:10px;color:#fbbf24;">{stars}</span><span style="color:#c4cfe0;">{short}</span></div>'
        st.markdown(f'<div style="background:#13131f;border:1px solid #1e1e30;border-radius:12px;padding:10px 14px;max-height:220px;overflow-y:auto;">{rows}</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div style="background:#13131f;border:1px solid #1e1e30;border-radius:12px;padding:10px 14px;color:#4a5568;font-size:12px;">Rate movies with the ⭐ button.</div>', unsafe_allow_html=True)

# -------------------------------------------------------
# WATCH HISTORY
# -------------------------------------------------------
st.markdown('<div class="section-title">👁️ Watch History</div>', unsafe_allow_html=True)
with st.expander("View your watch history", expanded=False):
    wh_data = user_system.get_user_data()
    wh = wh_data.get("watch_history", [])
    if wh:
        for w in reversed(wh[-12:]):
            if isinstance(w, dict):
                t  = w.get("title", "Unknown")
                dt = w.get("watched_at", "")
                g  = ", ".join(w.get("genres", [])[:2]) or "—"
                md = w.get("mood_at_time", "?")
            else:
                t, dt, g, md = str(w), "", "—", "?"
            st.markdown(f'🎬 <b>{t}</b> &nbsp; <span style="color:#64748b;font-size:11px;">{dt} | {md} | {g}</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span style="color:#64748b;font-size:13px;">No watch history yet.</span>', unsafe_allow_html=True)

# -------------------------------------------------------
# ANALYTICS
# -------------------------------------------------------
st.markdown('<div class="section-title">📊 Analytics Dashboard</div>', unsafe_allow_html=True)

analytics_data = user_system.get_user_data()
insights = get_user_insights(analytics_data)

qm = st.columns(6)
metrics = [
    ("👍", insights["total_likes"],     "Likes"),
    ("👎", insights["total_dislikes"],  "Dislikes"),
    ("❤️", insights["total_favorites"], "Favorites"),
    ("👁️", insights["total_watched"],   "Watched"),
    ("⭐", insights["total_ratings"],   "Rated"),
    ("🎭", len(analytics_data.get("mood_history",[])), "Mood Sessions"),
]
for col, (icon, val, lbl) in zip(qm, metrics):
    with col:
        st.markdown(f'<div class="metric-card"><div class="metric-val">{val}</div><div class="metric-lbl">{icon} {lbl}</div></div>', unsafe_allow_html=True)

st.markdown("<br/>", unsafe_allow_html=True)
gc1, gc2 = st.columns(2)
with gc1:
    st.markdown("**🎬 Genre Preferences (net score)**")
    top_genres = insights.get("top_genres", [])
    if top_genres:
        max_abs = max(abs(sc) for _, sc in top_genres) or 1
        for g, sc in top_genres:
            pct = int((abs(sc) / max_abs) * 100)
            color = "#10b981" if sc >= 0 else "#ef4444"
            st.markdown(f"""
            <div style="margin:4px 0;">
              <div style="display:flex;justify-content:space-between;font-size:12px;color:#c4cfe0;">
                <span>{g}</span><span style="color:{color};">{sc:+d}</span>
              </div>
              <div style="background:#1e1e30;height:4px;border-radius:2px;margin-top:2px;">
                <div style="width:{pct}%;height:100%;background:{color};border-radius:2px;"></div>
              </div>
            </div>""", unsafe_allow_html=True)
    else:
        st.markdown('<span style="color:#64748b;font-size:12px;">Like, dislike or watch movies to build genre data.</span>', unsafe_allow_html=True)

with gc2:
    st.markdown("**🧠 Mood History**")
    mood_dist = insights.get("mood_distribution", {})
    if mood_dist:
        total_m = sum(mood_dist.values())
        for mood, cnt in sorted(mood_dist.items(), key=lambda x: x[1], reverse=True):
            pct = int((cnt / total_m) * 100)
            st.markdown(f"""
            <div style="margin:4px 0;">
              <div style="display:flex;justify-content:space-between;font-size:12px;color:#c4cfe0;">
                <span>{MOOD_LABELS.get(mood, mood)}</span><span style="color:#a855f7;">{cnt}× ({pct}%)</span>
              </div>
              <div style="background:#1e1e30;height:4px;border-radius:2px;margin-top:2px;">
                <div style="width:{pct}%;height:100%;background:linear-gradient(90deg,#a855f7,#06b6d4);border-radius:2px;"></div>
              </div>
            </div>""", unsafe_allow_html=True)
    else:
        st.markdown('<span style="color:#64748b;font-size:12px;">Click any mode button to start recording mood history.</span>', unsafe_allow_html=True)

st.markdown("<br/>", unsafe_allow_html=True)
fig = plot_user_activity(analytics_data)
st.pyplot(fig, use_container_width=True)
import matplotlib.pyplot as _plt
_plt.close(fig)

# -------------------------------------------------------
# AI PROFILE
# -------------------------------------------------------
st.markdown('<div class="section-title">🤖 Your AI Viewer Profile</div>', unsafe_allow_html=True)
bias    = ml_model.get_recommendation_bias(analytics_data)
profile = bias.get("profile", "new_user")
note    = bias.get("note", "")
icons_map = {"diverse_explorer":"🗺️","casual_skeptic":"🤨","genre_loyalist":"🎭","new_user":"👋","power_user":"⚡","balanced_viewer":"⚖️","picky_viewer":"🧐"}
icon = icons_map.get(profile, "🎬")
st.markdown(f"""
<div class="info-banner" style="font-size:15px;">
  {icon} &nbsp; Viewer Profile: <b>{profile.replace("_"," ").title()}</b>
  <br/><span style="font-size:12px;color:#94a3b8;">{note}</span>
</div>""", unsafe_allow_html=True)

# -------------------------------------------------------
# FLOATING CHATBOT
# -------------------------------------------------------
render_chatbot(st.session_state.current_profile)