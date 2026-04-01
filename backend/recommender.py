import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

def recommend_food(df, health_condition, user_id, top_n=5):

    # Filter dataset
    filtered_df = df[df["health_condition"].str.lower() == health_condition.lower()]

    if filtered_df.empty:
        return ["No data available for this health condition"]

    user_item_matrix = filtered_df.pivot_table(
        index='user_id',
        columns='food_name',
        values='rating'
    ).fillna(0)

    # Ensure user_id type matches
    user_item_matrix.index = user_item_matrix.index.astype(str)
    user_id = str(user_id)

    # If user not found
    if user_id not in user_item_matrix.index:
        popular_foods = (
            filtered_df.groupby("food_name")["rating"]
            .mean()
            .sort_values(ascending=False)
            .head(top_n)
            .index.tolist()
        )
        return popular_foods

    # ✅ FIX: compute similarity
    item_similarity = cosine_similarity(user_item_matrix.T)

    item_similarity_df = pd.DataFrame(
        item_similarity,
        index=user_item_matrix.columns,
        columns=user_item_matrix.columns
    )

    user_ratings = user_item_matrix.loc[user_id]
    scores = pd.Series(dtype=float)

    for food, rating in user_ratings.items():
        if rating > 0:
            similar_foods = item_similarity_df[food]
            scores = scores.add(similar_foods * rating, fill_value=0)

    eaten_foods = user_ratings[user_ratings > 0].index
    scores = scores.drop(eaten_foods, errors="ignore")

    return scores.sort_values(ascending=False).head(top_n).index.tolist()