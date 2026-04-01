import requests
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import mean_absolute_error, mean_squared_error
import os

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(page_title="NutriAI Diet Recommender", page_icon="🥗", layout="wide")

# -----------------------------
# CSS
# -----------------------------
def local_css(file_name):
    if os.path.exists(file_name):
        with open(file_name) as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

local_css("style.css")

# -----------------------------
# Dataset Path
# -----------------------------
DATA_PATH = "../data/diet_dataset.csv"

# -----------------------------
# Load & Save Functions
# -----------------------------
@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

def save_data(dataframe):
    dataframe.to_csv(DATA_PATH, index=False)
    st.session_state.df = dataframe

# -----------------------------
# Session Data
# -----------------------------
if "df" not in st.session_state:
    st.session_state.df = load_data()

df = st.session_state.df

# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.title("💚 NutriCare")

menu = st.sidebar.radio(
    "Menu",
    [
        "Home (Recommendation)",
        "Add User",
        "Edit User",
        "Delete User",
        "Evaluation Metrics"
    ]
)

# =====================================================
# HOME - RECOMMENDATION SYSTEM
# =====================================================
if menu == "Home (Recommendation)":

    st.title("🥗 Diet Recommendation System")

    if st.checkbox("Show Raw Data"):
        st.dataframe(df)

    # Filter by condition
    condition_type = st.selectbox("Select Health Condition", df['health_condition'].unique())
    df_condition = df[df['health_condition'] == condition_type]

    # USER-ITEM MATRIX
    user_item_matrix = df_condition.pivot_table(
        index='user_id',
        columns='food_name',
        values='rating'
    ).fillna(0)

    # SIMILARITY MATRIX
    item_similarity = cosine_similarity(user_item_matrix.T)
    item_similarity_df = pd.DataFrame(
        item_similarity,
        index=user_item_matrix.columns,
        columns=user_item_matrix.columns
    )

    # USER SELECT
    user_id = st.selectbox("Select User", user_item_matrix.index)

    # RECOMMENDATION FUNCTION
    def recommend_food(user_id, top_n=5):

        user_ratings = user_item_matrix.loc[user_id]
        scores = pd.Series(dtype=float)

        for food, rating in user_ratings.items():
            if rating > 0:
                similar_foods = item_similarity_df[food]
                scores = scores.add(similar_foods * rating, fill_value=0)

        # Remove already eaten foods
        eaten_foods = user_ratings[user_ratings > 0].index
        scores = scores.drop(eaten_foods, errors="ignore")

        return scores.sort_values(ascending=False).head(top_n)

    # BUTTON
    if st.button("🍽 Recommend Foods"):

        url = f"http://127.0.0.1:8000/recommend/{condition_type}/{user_id}"
        response = requests.get(url)

        if response.status_code == 200:
            data = response.json()
            foods = data["recommended_foods"]

            st.subheader("🥗 Recommended Foods")

            for food in foods:
                st.success(food)
        else:
            st.error("Failed to fetch recommendations")
# =====================================================
# ADD USER
# =====================================================
elif menu == "Add User":

    st.title("👤 Add New User")

    new_user_id = st.text_input("User ID")
    health_condition = st.selectbox("Health Condition", df['health_condition'].unique())

    food_name = st.text_input("Food Name")
    rating = st.slider("Rating", 1, 5)
    calories = st.number_input("Calories", min_value=0, step=1)

    if st.button("Add User"):
        if new_user_id and food_name:

            new_row = pd.DataFrame([{
                "user_id": new_user_id,
                "health_condition": health_condition,
                "food_name": food_name,
                "rating": rating,
                "calories": calories
            }])

            df = pd.concat([df, new_row], ignore_index=True)
            save_data(df)

            st.success("✅ User added successfully!")

        else:
            st.error("Please fill all fields")

# =====================================================
# EDIT USER
# =====================================================
elif menu == "Edit User":

    st.title("✏️ Edit User")

    selected_user = st.selectbox("Select User", df['user_id'].unique())
    user_data = df[df['user_id'] == selected_user]

    selected_food = st.selectbox("Select Food", user_data['food_name'])

    row_index = df[
        (df['user_id'] == selected_user) &
        (df['food_name'] == selected_food)
    ].index[0]

    current_rating = int(df.loc[row_index, 'rating'])
    current_calories = int(df.loc[row_index, 'calories'])

    new_rating = st.slider("New Rating", 1, 5, value=current_rating)
    new_calories = st.number_input("Edit Calories", value=current_calories)

    if st.button("Update User"):

        df.loc[row_index, 'rating'] = new_rating
        df.loc[row_index, 'calories'] = new_calories

        save_data(df)

        st.success("✅ User updated successfully!")

# =====================================================
# DELETE USER
# =====================================================
elif menu == "Delete User":

    st.title("🗑 Delete User")

    selected_user = st.selectbox("Select User to Delete", df['user_id'].unique())

    if st.button("Delete User"):

        df = df[df['user_id'] != selected_user]
        save_data(df)

        st.warning("User deleted successfully!")

# =====================================================
# EVALUATION METRICS
# =====================================================
elif menu == "Evaluation Metrics":

    st.title("📊 Model Evaluation Metrics")

    # MAE & RMSE
    y_true = df["rating"]
    global_mean = df["rating"].mean()
    y_pred = np.full(len(y_true), global_mean)

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    st.subheader("Rating Prediction Error")
    st.write(f"MAE : {round(mae,3)}")
    st.write(f"RMSE: {round(rmse,3)}")

    # Precision & Recall
    def precision_recall_at_k(k=5, threshold=4):

        users = df["user_id"].unique()
        precision_list = []
        recall_list = []

        for user in users:

            user_data = df[df["user_id"] == user]

            liked_items = user_data[user_data["rating"] >= threshold]["food_name"].tolist()
            recommended = user_data.sort_values(by="rating", ascending=False).head(k)["food_name"].tolist()

            tp = len(set(liked_items) & set(recommended))

            precision = tp / k if k != 0 else 0
            recall = tp / len(liked_items) if len(liked_items) != 0 else 0

            precision_list.append(precision)
            recall_list.append(recall)

        return np.mean(precision_list), np.mean(recall_list)

    precision, recall = precision_recall_at_k()

    st.subheader("Recommendation Quality")
    st.write(f"Precision@5 : {round(precision,3)}")
    st.write(f"Recall@5    : {round(recall,3)}")
