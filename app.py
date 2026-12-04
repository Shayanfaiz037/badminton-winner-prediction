import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Badminton AI Predictor", page_icon="🏸", layout="wide")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# These filenames match the spaces visible in your GitHub file list.
MODEL_FILE = os.path.join(BASE_DIR, "badminton_model .pkl")
PLAYER_DATA_FILE = os.path.join(BASE_DIR, "badminton_player_data .pkl")


@st.cache_resource
def load_model():
    missing = [p for p in (MODEL_FILE, PLAYER_DATA_FILE) if not os.path.isfile(p)]
    if missing:
        raise FileNotFoundError(
            f"Missing: {[os.path.basename(p) for p in missing]}. "
            f"Files in app folder: {os.listdir(BASE_DIR)}"
        )
    return joblib.load(MODEL_FILE), joblib.load(PLAYER_DATA_FILE)


try:
    model, data = load_model()
except Exception as error:
    st.error("Could not load the trained model files.")
    st.exception(error)
    st.stop()

elo = data["elo"]
player_stats = data["player_stats"]
h2h = data["h2h"]
feature_columns = data["feature_columns"]
players = sorted(player_stats.keys())

if len(players) < 2:
    st.error("The player data must contain at least two players.")
    st.stop()

st.title("🏸 Badminton Match Winner Predictor")
st.caption("AI-powered Men's Singles Match Prediction")
st.info("Select two players to estimate their winning probabilities from historical match data.")
st.divider()

st.subheader("Select Players")
col1, col2 = st.columns(2)

default1 = "Lakshya SEN" if "Lakshya SEN" in players else players[0]
default2 = "Viktor AXELSEN" if "Viktor AXELSEN" in players else players[1]

with col1:
    player1 = st.selectbox("Player A", players, index=players.index(default1))
with col2:
    player2 = st.selectbox("Player B", players, index=players.index(default2))


def get_stats(player):
    return player_stats.get(player, {"matches": 0, "wins": 0, "recent": []})


def predict_match(p1, p2):
    s1, s2 = get_stats(p1), get_stats(p2)
    elo1, elo2 = elo.get(p1, 1500), elo.get(p2, 1500)

    wr1 = s1["wins"] / s1["matches"] if s1["matches"] else 0.5
    wr2 = s2["wins"] / s2["matches"] if s2["matches"] else 0.5

    recent1, recent2 = list(s1["recent"]), list(s2["recent"])
    form1 = float(np.mean(recent1)) if recent1 else 0.5
    form2 = float(np.mean(recent2)) if recent2 else 0.5

    h1, h2 = h2h.get((p1, p2), 0), h2h.get((p2, p1), 0)
    h2h_diff = ((h1 + 1) / (h1 + h2 + 2)) - 0.5

    features = pd.DataFrame([{
        "elo_diff": elo1 - elo2,
        "winrate_diff": wr1 - wr2,
        "recent_form_diff": form1 - form2,
        "h2h_diff": h2h_diff,
        "experience_diff": s1["matches"] - s2["matches"]
    }])[feature_columns]

    probabilities = model.predict_proba(features)[0]
    classes = list(model.classes_)
    p1_probability = float(probabilities[classes.index(1)])
    p2_probability = float(probabilities[classes.index(0)])
    return p1_probability, p2_probability


if st.button("Predict Match Winner", type="primary", use_container_width=True):
    if player1 == player2:
        st.warning("Please select two different players.")
    else:
        try:
            prob1, prob2 = predict_match(player1, player2)
            st.divider()
            st.subheader("🏆 Match Prediction")

            c1, c2 = st.columns(2)
            c1.metric(player1, f"{prob1 * 100:.2f}%")
            c2.metric(player2, f"{prob2 * 100:.2f}%")

            winner = player1 if prob1 >= prob2 else player2
            st.success(f"Predicted winner: {winner}")

            st.subheader("Winning Probability")
            chart = pd.DataFrame({
                "Player": [player1, player2],
                "Winning probability (%)": [prob1 * 100, prob2 * 100]
            })
            st.bar_chart(chart.set_index("Player"))

            stats1, stats2 = get_stats(player1), get_stats(player2)
            st.divider()
            st.subheader("Player Statistics")
            comparison = pd.DataFrame({
                player1: [
                    elo.get(player1, 1500), stats1["matches"], stats1["wins"],
                    stats1["wins"] / stats1["matches"] * 100 if stats1["matches"] else 0
                ],
                player2: [
                    elo.get(player2, 1500), stats2["matches"], stats2["wins"],
                    stats2["wins"] / stats2["matches"] * 100 if stats2["matches"] else 0
                ]
            }, index=["Elo rating", "Total matches", "Total wins", "Win rate (%)"])
            st.dataframe(comparison, use_container_width=True)

            st.subheader("Head-to-Head Record")
            h1, h2 = h2h.get((player1, player2), 0), h2h.get((player2, player1), 0)
            hc1, hc2 = st.columns(2)
            hc1.metric(f"{player1} wins", h1)
            hc2.metric(f"{player2} wins", h2)

        except Exception as error:
            st.error("Prediction could not be completed.")
            st.exception(error)

st.divider()
st.caption("Badminton AI Predictor | Predictions are estimates, not guaranteed outcomes.")
