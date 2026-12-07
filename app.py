import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

with Path(__file__).with_name("model.pickle").open("rb") as file:
    artifact = pickle.load(file)

model = artifact["model"]
feature_columns = artifact["feature_columns"]

st.title("Прогноз цены автомобиля")
eda_tab, predict_tab, weights_tab = st.tabs(["EDA", "Прогноз", "Веса модели"])

with eda_tab:
    eda = pd.read_csv(Path(__file__).with_name("eda.csv"))

    st.subheader("Распределение таргета")
    counts, edges = np.histogram(eda["selling_price"], bins=20)
    st.bar_chart(pd.Series(counts, index=edges[:-1], name="Число автомобилей"))

    st.subheader("Цена и год выпуска")
    st.scatter_chart(eda, x="year", y="selling_price")

with predict_tab:
    uploaded = st.file_uploader("Загрузи CSV в формате example.csv", type="csv")

    if uploaded is not None:
        cars = pd.read_csv(uploaded)
        x = cars.drop(columns="selling_price", errors="ignore").fillna(artifact["medians"])

        try:
            x["seats"] = x["seats"].astype(int)

            words = x["name"].str.split()
            x["model_prefix"] = words.str[:2].str.join(" ")
            x["name"] = words.str[0]

            year = x["year"] - 2000
            x["power_per_liter"] = x["max_power"] * 1000 / x["engine"]
            x["year_squared"] = year ** 2
            x["year_km_interaction"] = year * x["km_driven"]
            x["log_km_driven"] = np.log1p(x["km_driven"])
            x["third_or_later_owner"] = x["owner"].isin(
                ["Third Owner", "Fourth & Above Owner"]
            ).astype(int)
            x["early_owner_trustmark"] = (
                x["owner"].isin(["First Owner", "Second Owner"])
                & x["seller_type"].eq("Trustmark Dealer")
            ).astype(int)

            categories = [
                "name", "fuel", "seller_type", "transmission",
                "owner", "seats", "model_prefix",
            ]
            x = pd.get_dummies(x, columns=categories, dtype=int)
            x = x.reindex(columns=feature_columns, fill_value=0)

            st.dataframe(cars.assign(predicted_price=model.predict(x).round()))
        except (KeyError, ValueError) as error:
            st.error(f"Проверь формат CSV по example.csv. Ошибка: {error}")

with weights_tab:
    st.subheader("Признаки с самыми большими весами по модулю")
    weights = pd.Series(model.named_steps["ridge"].coef_, index=feature_columns)
    st.bar_chart(weights.sort_values(key=abs, ascending=False).head(15))