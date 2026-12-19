import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor

st.set_page_config(page_title="Wycena Mieszkań – Data Science", page_icon="🏠", layout="wide")

@st.cache_data
def load_data():
    return pd.read_csv("mieszkania_clean.csv")

@st.cache_resource
def train_model(df):
    features = ['powierzchnia', 'liczba_pokoi', 'odleglosc_centrum_km', 'rok_budowy', 'pietro', 'standard', 'miejsce_parkingowe']
    X = df[features]
    y = df['cena']

    num_features = ['powierzchnia', 'liczba_pokoi', 'odleglosc_centrum_km', 'rok_budowy', 'pietro', 'miejsce_parkingowe']
    cat_features = ['standard']

    preprocessor = ColumnTransformer(transformers=[
        ('num', StandardScaler(), num_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), cat_features)
    ])

    model = Pipeline([
        ('prep', preprocessor),
        ('model', RandomForestRegressor(n_estimators=200, random_state=42))
    ])
    model.fit(X, y)
    return model

df = load_data()
model = train_model(df)

st.title("🏠 Prognozowanie Cen Mieszkań")
st.markdown("Interaktywny dashboard analityczny oraz kalkulator wyceny oparty na modelu **Random Forest**.")

# Panel boczny - wprowadzanie danych
st.sidebar.header("Parametry mieszkania")
powierzchnia = st.sidebar.slider("Powierzchnia (m²)", 22.0, 150.0, 58.0, 1.0)
liczba_pokoi = st.sidebar.selectbox("Liczba pokoi", [1, 2, 3, 4, 5], index=2)
odleglosc = st.sidebar.slider("Odległość od centrum (km)", 0.5, 18.0, 4.0, 0.5)
rok_budowy = st.sidebar.slider("Rok budowy", 1960, 2025, 2010)
pietro = st.sidebar.slider("Piętro", 0, 10, 3)
standard = st.sidebar.selectbox("Standard wykończenia", ["Do remontu", "Dobry", "Wysoki"], index=1)
parking = st.sidebar.checkbox("Miejsce parkingowe", value=True)

# Predykcja
input_data = pd.DataFrame([{
    'powierzchnia': powierzchnia,
    'liczba_pokoi': liczba_pokoi,
    'odleglosc_centrum_km': odleglosc,
    'rok_budowy': rok_budowy,
    'pietro': pietro,
    'standard': standard,
    'miejsce_parkingowe': 1 if parking else 0
}])

przewidywana_cena = model.predict(input_data)[0]
cena_m2 = przewidywana_cena / powierzchnia

# Kafelki z wynikiem
col1, col2, col3 = st.columns(3)
col1.metric("Szacowana cena mieszkania", f"{przewidywana_cena:,.0f} PLN".replace(",", " "))
col2.metric("Szacowana cena za m²", f"{cena_m2:,.0f} PLN/m²".replace(",", " "))
col3.metric("Liczba ogłoszeń w bazie", f"{len(df)}")

st.divider()

# Interaktywne wykresy
tab1, tab2 = st.tabs(["📊 Analiza rynku", "📋 Dane źródłowe"])

with tab1:
    c1, c2 = st.columns(2)
    with c1:
        fig_scatter = px.scatter(
            df, x="powierzchnia", y="cena", color="standard",
            title="Cena mieszkania vs Powierzchnia",
            labels={"powierzchnia": "Powierzchnia (m²)", "cena": "Cena (PLN)"}
        )
        st.plotly_chart(fig_scatter, use_container_width=True)
    with c2:
        fig_box = px.box(
            df, x="standard", y="cena_za_m2", color="standard",
            title="Cena za m² według standardu",
            labels={"standard": "Standard", "cena_za_m2": "Cena za m² (PLN)"}
        )
        st.plotly_chart(fig_box, use_container_width=True)

with tab2:
    st.dataframe(df.head(100), use_container_width=True)
