import os
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

st.write("Application directory:", BASE_DIR)
st.write("Files available:", os.listdir(BASE_DIR))

st.write(
    "Model exists:",
    os.path.exists(
        os.path.join(BASE_DIR, "badminton_model.pkl")
    )
)

import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Page configuration
st.set_page_config(
    page_title="Badminton AI Predictor",
    page_icon="🏸",
    layout="wide"
)

# Load trained model and player data
import joblib
import os


@st.cache_resource
def load_model():
    model_path = os.path.join(
        BASE_DIR, "badminton_model .pkl"
    )

    data_path = os.path.join(
        BASE_DIR, "badminton_player_data .pkl"
    )

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model missing: {os.listdir(BASE_DIR)}"
        )

    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Player data missing: {os.listdir(BASE_DIR)}"
        )

    model = joblib.load(model_path)
    data = joblib.load(data_path)

    return model, data

model, data = load_model()


    
model_path = os.path.join(
    BASE_DIR, "badminton_model .pkl"
)

data_path = os.path.join(
    BASE_DIR, "badminton_player_data .pkl"
)


    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model missing. Available files: {os.listdir(BASE_DIR)}"
        )

    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Player data missing. Available files: {os.listdir(BASE_DIR)}"
        )

    model = joblib.load(model_path)
    data = joblib.load(data_path)

    return model, data

model, data = load_model()


elo = data["elo"]
player_stats = data["player_stats"]
h2h = data["h2h"]
feature_columns = data["feature_columns"]

players = sorted(player_stats.keys())

# Header
st.title("🏸 Badminton Match Winner Predictor")
st.caption("AI-powered Men's Singles Match Prediction")
st.divider()

st.subheader("Select Players")

col1, col2 = st.columns(2)

with col1:
    player1 = st.selectbox(
        "Player A",
        players,
        index=players.index("Lakshya SEN")
        if "Lakshya SEN" in players else 0
    )

with col2:
    default_index = (
        players.index("Viktor AXELSEN")
        if "Viktor AXELSEN" in players else min(1, len(players)-1)
    )

    player2 = st.selectbox(
        "Player B",
        players,
        index=default_index
    )

def get_stats(player):
    return player_stats.get(
        player,
        {"matches": 0, "wins": 0, "recent": []}
    )

def predict_match(p1, p2):

    if p1 == p2:
        return None, None

    s1 = get_stats(p1)
    s2 = get_stats(p2)

    elo1 = elo.get(p1, 1500)
    elo2 = elo.get(p2, 1500)

    wr1 = s1["wins"] / s1["matches"] if s1["matches"] else 0.5
    wr2 = s2["wins"] / s2["matches"] if s2["matches"] else 0.5

    recent1 = list(s1["recent"])
    recent2 = list(s2["recent"])

    form1 = np.mean(recent1) if recent1 else 0.5
    form2 = np.mean(recent2) if recent2 else 0.5

    h1 = h2h.get((p1, p2), 0)
    h2 = h2h.get((p2, p1), 0)

    h2h_diff = ((h1 + 1) / (h1 + h2 + 2)) - 0.5

    input_data = pd.DataFrame([{
        "elo_diff": elo1 - elo2,
        "winrate_diff": wr1 - wr2,
        "recent_form_diff": form1 - form2,
        "h2h_diff": h2h_diff,
        "experience_diff": s1["matches"] - s2["matches"]
    }])[feature_columns]

    probabilities = model.predict_proba(input_data)[0]

    classes = list(model.classes_)
    prob1 = probabilities[classes.index(1)]
    prob2 = probabilities[classes.index(0)]

    return prob1, prob2

if st.button("Predict Match Winner", type="primary",
             use_container_width=True):

    if player1 == player2:
        st.error("Please select two different players.")

    else:
        prob1, prob2 = predict_match(player1, player2)

        st.divider()
        st.subheader("🏆 Match Prediction")

        c1, c2 = st.columns(2)

        with c1:
            st.metric(player1, f"{prob1*100:.2f}%")

        with c2:
            st.metric(player2, f"{prob2*100:.2f}%")

        winner = player1 if prob1 > prob2 else player2

        st.success(f"Predicted Winner: {winner}")

        st.subheader("Winning Probability")

        chart_data = pd.DataFrame({
            "Player": [player1, player2],
            "Winning Probability (%)": [
                prob1 * 100,
                prob2 * 100
            ]
        })

        st.bar_chart(
            chart_data.set_index("Player")
        )

        # Player comparison
        st.divider()
        st.subheader("Player Statistics")

        s1 = get_stats(player1)
        s2 = get_stats(player2)

        comparison = pd.DataFrame({
            player1: [
                elo.get(player1, 1500),
                s1["matches"],
                s1["wins"],
                s1["wins"] / s1["matches"] * 100
                if s1["matches"] else 0
            ],
            player2: [
                elo.get(player2, 1500),
                s2["matches"],
                s2["wins"],
                s2["wins"] / s2["matches"] * 100
                if s2["matches"] else 0
            ]
        }, index=[
            "Elo Rating",
            "Total Matches",
            "Total Wins",
            "Win Rate (%)"
        ])

        st.dataframe(comparison, use_container_width=True)

        st.subheader("Head-to-Head Record")

        h1 = h2h.get((player1, player2), 0)
        h2 = h2h.get((player2, player1), 0)

        st.write(f"**{player1}:** {h1} wins")
        st.write(f"**{player2}:** {h2} wins")

st.divider()

st.caption(
    "Badminton AI Predictor | Machine Learning Project | "
    "Predictions are estimates, not guaranteed match outcomes."
)


import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Page configuration
st.set_page_config(
    page_title="Badminton AI Predictor",
    page_icon="🏸",
    layout="wide"
)

# Load trained model and player data
@st.cache_resource
def load_model():
    model = joblib.load("badminton_model.pkl")
    data = joblib.load("badminton_player_data.pkl")
    return model, data

model, data = load_model()

elo = data["elo"]
player_stats = data["player_stats"]
h2h = data["h2h"]
feature_columns = data["feature_columns"]

players = sorted(player_stats.keys())

# Header
st.title("🏸 Badminton Match Winner Predictor")
st.caption("AI-powered Men's Singles Match Prediction")
st.divider()

st.subheader("Select Players")

col1, col2 = st.columns(2)

with col1:
    player1 = st.selectbox(
        "Player A",
        players,
        index=players.index("Lakshya SEN")
        if "Lakshya SEN" in players else 0
    )

with col2:
    default_index = (
        players.index("Viktor AXELSEN")
        if "Viktor AXELSEN" in players else min(1, len(players)-1)
    )

    player2 = st.selectbox(
        "Player B",
        players,
        index=default_index
    )

def get_stats(player):
    return player_stats.get(
        player,
        {"matches": 0, "wins": 0, "recent": []}
    )

def predict_match(p1, p2):

    if p1 == p2:
        return None, None

    s1 = get_stats(p1)
    s2 = get_stats(p2)

    elo1 = elo.get(p1, 1500)
    elo2 = elo.get(p2, 1500)

    wr1 = s1["wins"] / s1["matches"] if s1["matches"] else 0.5
    wr2 = s2["wins"] / s2["matches"] if s2["matches"] else 0.5

    recent1 = list(s1["recent"])
    recent2 = list(s2["recent"])

    form1 = np.mean(recent1) if recent1 else 0.5
    form2 = np.mean(recent2) if recent2 else 0.5

    h1 = h2h.get((p1, p2), 0)
    h2 = h2h.get((p2, p1), 0)

    h2h_diff = ((h1 + 1) / (h1 + h2 + 2)) - 0.5

    input_data = pd.DataFrame([{
        "elo_diff": elo1 - elo2,
        "winrate_diff": wr1 - wr2,
        "recent_form_diff": form1 - form2,
        "h2h_diff": h2h_diff,
        "experience_diff": s1["matches"] - s2["matches"]
    }])[feature_columns]

    probabilities = model.predict_proba(input_data)[0]

    classes = list(model.classes_)
    prob1 = probabilities[classes.index(1)]
    prob2 = probabilities[classes.index(0)]

    return prob1, prob2

if st.button("Predict Match Winner", type="primary",
             use_container_width=True):

    if player1 == player2:
        st.error("Please select two different players.")

    else:
        prob1, prob2 = predict_match(player1, player2)

        st.divider()
        st.subheader("🏆 Match Prediction")

        c1, c2 = st.columns(2)

        with c1:
            st.metric(player1, f"{prob1*100:.2f}%")

        with c2:
            st.metric(player2, f"{prob2*100:.2f}%")

        winner = player1 if prob1 > prob2 else player2

        st.success(f"Predicted Winner: {winner}")

        st.subheader("Winning Probability")

        chart_data = pd.DataFrame({
            "Player": [player1, player2],
            "Winning Probability (%)": [
                prob1 * 100,
                prob2 * 100
            ]
        })

        st.bar_chart(
            chart_data.set_index("Player")
        )

        # Player comparison
        st.divider()
        st.subheader("Player Statistics")

        s1 = get_stats(player1)
        s2 = get_stats(player2)

        comparison = pd.DataFrame({
            player1: [
                elo.get(player1, 1500),
                s1["matches"],
                s1["wins"],
                s1["wins"] / s1["matches"] * 100
                if s1["matches"] else 0
            ],
            player2: [
                elo.get(player2, 1500),
                s2["matches"],
                s2["wins"],
                s2["wins"] / s2["matches"] * 100
                if s2["matches"] else 0
            ]
        }, index=[
            "Elo Rating",
            "Total Matches",
            "Total Wins",
            "Win Rate (%)"
        ])

        st.dataframe(comparison, use_container_width=True)

        st.subheader("Head-to-Head Record")

        h1 = h2h.get((player1, player2), 0)
        h2 = h2h.get((player2, player1), 0)

        st.write(f"**{player1}:** {h1} wins")
        st.write(f"**{player2}:** {h2} wins")

st.divider()

st.caption(
    "Badminton AI Predictor | Machine Learning Project | "
    "Predictions are estimates, not guaranteed match outcomes."
)
