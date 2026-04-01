from fastapi import FastAPI
import pandas as pd
from recommender import recommend_food

app = FastAPI()

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR,"diet_dataset.csv")

from fastapi import FastAPI
import pandas as pd
from recommender import recommend_food
import os

app = FastAPI()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ✅ FIXED PATH
DATA_PATH = os.path.join(BASE_DIR, "..", "data", "diet_dataset.csv")

print("Loading dataset from:", DATA_PATH)

df = pd.read_csv(DATA_PATH)

print("Preprocessing data...")

# Precompute once
from recommender import recommend_food

def precompute():
    global df
    return df

precomputed_data = precompute()

print("Ready!")

print("Dataset loaded successfully!")

@app.get("/")
def home():
    return {"message": "Diet Recommendation API Running"}

@app.get("/recommend/{health_condition}/{user_id}")
def recommend(health_condition: str, user_id: str):

    foods = recommend_food(precomputed_data, health_condition, user_id)

    return {
        "health_condition": health_condition,
        "user_id": user_id,
        "recommended_foods": foods
    }