

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.utils import resample
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier


@st.cache_resource
def load_and_train_ml_model():
    # --- Check for existing models including segmentation ---
    required_files = [
        "ml_model.pkl", "scaler.pkl", "features.pkl",
        "kmeans.pkl", "seg_scaler.pkl", "segment_map.pkl"
    ]
    
    if all(os.path.exists(f) for f in required_files):
        with open("ml_model.pkl", "rb") as f:
            model = pickle.load(f)
        with open("scaler.pkl", "rb") as f:
            scaler = pickle.load(f)
        with open("features.pkl", "rb") as f:
            selected_features = pickle.load(f)
        with open("kmeans.pkl", "rb") as f:
            kmeans = pickle.load(f)
        with open("seg_scaler.pkl", "rb") as f:
            seg_scaler = pickle.load(f)
        with open("segment_map.pkl", "rb") as f:
            segment_map = pickle.load(f)
            
        return model, scaler, selected_features, kmeans, seg_scaler, segment_map

    # --- Otherwise, train fresh ---

    # --- Otherwise, train fresh ---
    df = pd.read_csv("marketing_campaign (1).csv", sep="\t")

    # Data Cleaning
    if "ID" in df.columns:
        df.drop("ID", axis=1, inplace=True)

    y = df["Response"]

    df = df.fillna(df.median(numeric_only=True))

    if "Dt_Customer" in df.columns:
        df["Dt_Customer"] = pd.to_datetime(df["Dt_Customer"], dayfirst=True)
        df["Customer_Days"] = (pd.Timestamp.today() - df["Dt_Customer"]).dt.days
        df.drop("Dt_Customer", axis=1, inplace=True)

    df = pd.get_dummies(df, drop_first=True)

    # Feature Engineering
    if "Year_Birth" in df.columns:
        df["Age"] = 2026 - df["Year_Birth"]

    spend_cols = [col for col in df.columns if "Mnt" in col]
    if spend_cols:
        df["Total_Spending"] = df[spend_cols].sum(axis=1)

    purchase_cols = [col for col in df.columns if "Purchases" in col]
    if purchase_cols:
        df["Total_Purchases"] = df[purchase_cols].sum(axis=1)

    if "NumWebPurchases" in df.columns and "NumWebVisitsMonth" in df.columns:
        df["Conversion_Rate"] = df["NumWebPurchases"] / (df["NumWebVisitsMonth"] + 1)

    if "Total_Spending" in df.columns and "Total_Purchases" in df.columns:
        df["Avg_Spending"] = df["Total_Spending"] / (df["Total_Purchases"] + 1)

    if "NumWebPurchases" in df.columns and "NumStorePurchases" in df.columns:
        df["Loyalty"] = df["NumWebPurchases"] + df["NumStorePurchases"]

    if "Recency" in df.columns:
        df["Recency_Score"] = 1 / (df["Recency"] + 1)

    for col in ["Z_CostContact", "Z_Revenue"]:
        if col in df.columns:
            df.drop(col, axis=1, inplace=True)

    # Customer Segmentation Improvements (KMeans + Scaling + Labeling)
    seg_features_list = ["Income", "Total_Spending", "Loyalty"]
    seg_data = df[seg_features_list].copy()
    
    # Clip extreme outliers specifically for the clustering inputs
    # so they don't squash the variance and skew cluster centers.
    seg_data["Income"] = seg_data["Income"].clip(upper=150000)
    seg_data["Total_Spending"] = seg_data["Total_Spending"].clip(upper=3000)
    
    seg_scaler = StandardScaler()
    seg_data_scaled = seg_scaler.fit_transform(seg_data)
    
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    df["Customer_Segment"] = kmeans.fit_predict(seg_data_scaled)
    
    # Cluster Labeling Logic
    centers = kmeans.cluster_centers_
    centers_original = seg_scaler.inverse_transform(centers)
    
    # Sort indices by Total_Spending (index 1 in centers_original)
    # centers_original structure: [Income, Total_Spending, Loyalty]
    spending_index = 1
    sorted_idx = np.argsort(centers_original[:, spending_index])
    
    # Map cluster IDs to labels: lowest -> Low, middle -> Moderate, highest -> Premium
    segment_map = {
        sorted_idx[0]: "Low",
        sorted_idx[1]: "Moderate",
        sorted_idx[2]: "Premium"
    }

    selected_features = [
        "Income",
        "Recency",
        "Total_Spending",
        "NumWebPurchases",
        "NumWebVisitsMonth",
        "Loyalty",
    ]

    X = df[selected_features]

    # Handle Class Imbalance
    X["Response"] = y

    majority = X[X.Response == 0]
    minority = X[X.Response == 1]

    if len(minority) > 0:
        minority_upsampled = resample(
            minority, replace=True, n_samples=len(majority), random_state=42
        )
        X_balanced = pd.concat([majority, minority_upsampled])
    else:
        X_balanced = X

    X = X_balanced.drop("Response", axis=1)
    y = X_balanced["Response"]

    # Train / Test Split + Scaling
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train XGBoost
    model = XGBClassifier(
        n_estimators=300,
        learning_rate=0.1,
        max_depth=5,
        subsample=0.8,
        use_label_encoder=False,
        eval_metric="logloss",
    )
    model.fit(X_train_scaled, y_train)

    # Save models to disk for next run
    with open("ml_model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open("scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    with open("features.pkl", "wb") as f:
        pickle.dump(selected_features, f)
    with open("kmeans.pkl", "wb") as f:
        pickle.dump(kmeans, f)
    with open("seg_scaler.pkl", "wb") as f:
        pickle.dump(seg_scaler, f)
    with open("segment_map.pkl", "wb") as f:
        pickle.dump(segment_map, f)

    return model, scaler, selected_features, kmeans, seg_scaler, segment_map


#Load & Train the NLP model


@st.cache_resource
def load_and_train_nlp_model():


    if os.path.exists("nlp_model.pkl") and os.path.exists("tfidf.pkl"):
        with open("nlp_model.pkl", "rb") as f:
            nlp_model = pickle.load(f)
        with open("tfidf.pkl", "rb") as f:
            tfidf = pickle.load(f)
        return nlp_model, tfidf

    chunks = pd.read_csv("Reviews.csv", chunksize=20000)
    df_text = pd.concat(
        [chunk[["Text", "Score"]] for i, chunk in enumerate(chunks) if i < 2]
    )
    df_text.dropna(inplace=True)

    def get_sentiment(score):
        if score >= 4:
            return 1
        elif score == 3:
            return 0
        else:
            return -1

    df_text["Sentiment"] = df_text["Score"].apply(get_sentiment)

    tfidf = TfidfVectorizer(max_features=5000, stop_words="english")
    X_text = tfidf.fit_transform(df_text["Text"])
    y_text = df_text["Sentiment"]

    nlp_model = LogisticRegression(max_iter=200)
    nlp_model.fit(X_text, y_text)

    with open("nlp_model.pkl", "wb") as f:
        pickle.dump(nlp_model, f)
    with open("tfidf.pkl", "wb") as f:
        pickle.dump(tfidf, f)

    return nlp_model, tfidf


def get_text_sentiment(text, nlp_model, tfidf):
    negative_keywords = ["not interested", "too expensive", "too high",
                         "waste", "terrible", "never", "hate", "bad",
                         "boring", "useless", "disappointed"]

    text_lower = text.lower()
    for word in negative_keywords:
        if word in text_lower:
            return -1


    text_vec = tfidf.transform([text])
    return nlp_model.predict(text_vec)[0]


def predict_campaign(input_data, customer_text, model, scaler, features, nlp_model, tfidf, kmeans, seg_scaler, segment_map):

    input_df = pd.DataFrame([input_data])[features]
    input_scaled = scaler.transform(input_df)
    prob = model.predict_proba(input_scaled)[0][1]

    # Customer Segmentation Prediction
    # Clip inputs to exactly match the threshold used in training
    clipped_income = min(input_data["Income"], 150000)
    clipped_spending = min(input_data["Total_Spending"], 3000)
    
    seg_input = pd.DataFrame([[clipped_income, clipped_spending, input_data["Loyalty"]]], 
                            columns=["Income", "Total_Spending", "Loyalty"])
    seg_scaled = seg_scaler.transform(seg_input)
    cluster_id = kmeans.predict(seg_scaled)[0]
    segment_label = segment_map[cluster_id]

    sentiment = get_text_sentiment(customer_text, nlp_model, tfidf)

    confidence_percent = float(f"{prob * 100:.2f}")
    prediction = "Success " if prob > 0.5 else "Not Successful "

    if prob > 0.7 and sentiment == 1:
        recommendation = "Target aggressively with premium offers"
        level = "High "
    elif prob > 0.5 and sentiment >= 0:
        recommendation = "Send personalized campaign"
        level = "Medium "
    elif sentiment == -1:
        recommendation = "Offer discounts or change messaging"
        level = "Low "
    else:
        recommendation = "Do not target now"
        level = "Very Low "

    return prediction, confidence_percent, level, recommendation, sentiment, segment_label
#Streamlit UI

def main():
    st.set_page_config(page_title="AI Marketing Predictor", page_icon="", layout="centered")

    st.title("AI Marketing Campaign Predictor")
    st.caption("Combines Machine Learning + NLP Sentiment Analysis to predict campaign success.")


    with st.spinner("Loading models... (only happens once)"):
        try:
            ml_model, scaler, features, kmeans, seg_scaler, segment_map = load_and_train_ml_model()
            nlp_model, tfidf = load_and_train_nlp_model()
        except FileNotFoundError as e:
            st.error(f" Data file not found: {e}\nMake sure 'marketing_campaign (1).csv' and 'Reviews.csv' are in the same folder.")
            st.stop()

    st.success("Models ready!")
    st.divider()


    st.header("Enter Customer Details")

    col1, col2 = st.columns(2)

    with col1:
        income = st.number_input(" Income ($)", min_value=0, max_value=200000, value=60000, step=1000)
        recency = st.number_input(" Recency (days since last purchase)", min_value=0, max_value=100, value=10)
        spending = st.number_input(" Total Spending", min_value=0, max_value=50000, value=600, step=100)

    with col2:
        web_purchases = st.number_input(" Number of Web Purchases", min_value=0, max_value=50, value=10)
        web_visits = st.number_input("Web Visits Per Month", min_value=0, max_value=50, value=5)
        loyalty = st.number_input(" Loyalty Score", min_value=0, max_value=100, value=5)

    st.divider()

    customer_text = st.text_area(
        " Customer Feedback / Review",
        "I am not interested, too expensive",
        help="Type what the customer said. This is analysed for sentiment."
    )


    if st.button("Predict Campaign Outcome", type="primary"):

        sample_input = {
            "Income": income,
            "Recency": recency,
            "Total_Spending": spending,
            "NumWebPurchases": web_purchases,
            "NumWebVisitsMonth": web_visits,
            "Loyalty": loyalty,
        }


        prediction, prob, level, rec, sentiment, segment_label = predict_campaign(
            sample_input, customer_text,
            ml_model, scaler, features,
            nlp_model, tfidf,
            kmeans, seg_scaler, segment_map
        )

        st.divider()
        st.subheader("Prediction Results")

        col_a, col_b, col_c = st.columns(3)

        with col_a:
            st.metric("Prediction", prediction)
            st.metric("Probability", f"{prob}%")

        with col_b:
            st.metric("Confidence Level", level)
            sentiment_text = "Positive" if sentiment == 1 else "Negative" if sentiment == -1 else "Neutral 😐"
            st.metric("Customer Sentiment", sentiment_text)
            
        with col_c:
            st.metric("Customer Segment", segment_label)

        st.info(f"**Recommendation:** {rec}")

        # Visual probability bar
        st.progress(int(prob))
        st.caption(f"Campaign success probability: {prob}%")


if __name__ == "__main__":
    main()