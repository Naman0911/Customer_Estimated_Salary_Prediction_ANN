import pandas as pd
import pickle
import streamlit as st
import tensorflow as tf

# -------------------- Page Config -------------------- #
st.set_page_config(
    page_title="Estimated Salary Prediction",
    page_icon="💰",
    layout="wide"
)

# -------------------- Custom CSS -------------------- #
st.markdown("""
<style>
.main {
    background-color: #0E1117;
}

.stButton>button {
    width: 100%;
    border-radius: 10px;
    height: 3em;
    font-size: 18px;
    font-weight: bold;
}

.result-box {
    padding: 20px;
    border-radius: 15px;
    text-align: center;
    font-size: 24px;
    font-weight: bold;
    background-color: rgba(0,255,0,0.15);
    color: #00cc66;
}
</style>
""", unsafe_allow_html=True)

# -------------------- Loading Model -------------------- #

model = tf.keras.models.load_model("reg_model.h5")

with open("input_scaler_reg.pkl", 'rb') as file:
    scaler = pickle.load(file)

with open("Label_gen_reg.pkl", 'rb') as file:
    label = pickle.load(file)

with open("Ohe_geo_reg.pkl", 'rb') as file:
    OHE = pickle.load(file)

# -------------------- Title -------------------- #

st.title("💰 Estimated Salary Prediction Dashboard")
st.markdown("Predict customer estimated salary using Deep Learning.")

# -------------------- Sidebar -------------------- #

st.sidebar.header("📝 Customer Details")

geography = st.sidebar.selectbox(
    "🌍 Geography",
    OHE.categories_[0]
)

gender = st.sidebar.selectbox(
    "👤 Gender",
    label.classes_
)

age = st.sidebar.slider(
    "🎂 Age",
    18,
    100,
    30
)

credit_score = st.sidebar.number_input(
    "💳 Credit Score",
    min_value=300,
    max_value=900,
    value=650
)

balance = st.sidebar.number_input(
    "💰 Balance",
    min_value=0.0
)

tenure = st.sidebar.slider(
    "📆 Tenure",
    0,
    12,
    5
)

num_of_products = st.sidebar.slider(
    "📦 Number of Products",
    1,
    4,
    1
)

has_cr_card = st.sidebar.selectbox(
    "💳 Has Credit Card",
    [0, 1]
)

is_active_member = st.sidebar.selectbox(
    "⚡ Is Active Member",
    [0, 1]
)

# -------------------- Input Data -------------------- #

# -------------------- Exited Feature -------------------- #

exited = st.sidebar.selectbox(
    "🚪 Exited",
    [0, 1]
)

# -------------------- Input Data -------------------- #

input_data = pd.DataFrame({
    'CreditScore': [credit_score],
    'Gender': [label.transform([gender])[0]],
    'Age': [age],
    'Tenure': [tenure],
    'Balance': [balance],
    'NumOfProducts': [num_of_products],
    'HasCrCard': [has_cr_card],
    'IsActiveMember': [is_active_member],
    'Exited': [exited]
})

# -------------------- Geography Encoding -------------------- #

geography_encoded = OHE.transform([[geography]]).toarray()

geo_df = pd.DataFrame(
    geography_encoded,
    columns=OHE.get_feature_names_out(['Geography'])
)

input_data = pd.concat([input_data, geo_df], axis=1)

# -------------------- Scaling -------------------- #

input_data_scaled = scaler.transform(input_data)

# -------------------- Prediction -------------------- #

if st.button("🔍 Predict Estimated Salary"):

    prediction = model.predict(input_data_scaled)

    predicted_salary = prediction[0][0]

    st.subheader("📈 Prediction Result")

    st.metric(
        label="Predicted Estimated Salary",
        value=f"{predicted_salary:,.2f}"
    )

    st.markdown(
        f"""
        <div class="result-box">
        💵 Predicted Salary: {predicted_salary:,.2f}
        </div>
        """,
        unsafe_allow_html=True
    )

# -------------------- Footer -------------------- #

st.markdown("---")
