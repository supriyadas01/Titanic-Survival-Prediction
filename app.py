
import streamlit as st
import pandas as pd
import joblib

# -------------------------------
# PAGE CONFIGURATION
# -------------------------------

st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="wide"
)

# -------------------------------
# CUSTOM CSS
# -------------------------------

st.markdown("""
<style>
.main {
    background-color: #101827;
}
.title {
    text-align: center;
    font-size: 42px;
    font-weight: bold;
    color: #38BDF8;
}
.subtitle {
    text-align: center;
    color: #CBD5E1;
    font-size: 18px;
}
.result {
    padding: 20px;
    border-radius: 12px;
    text-align: center;
}
</style>
""", unsafe_allow_html=True)

# -------------------------------
# LOAD TRAINED MODEL
# -------------------------------

saved_data = joblib.load("models/titanic_model.pkl")

model = saved_data["model"]
features = saved_data["features"]

# -------------------------------
# HEADER
# -------------------------------

st.markdown(
    '<div class="title">🚢 Titanic Survival Predictor</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Machine Learning Based Passenger Survival Prediction</div>',
    unsafe_allow_html=True
)

st.write("")
st.info(
    "Enter passenger information below to estimate "
    "the probability of survival."
)

# -------------------------------
# INPUT FORM
# -------------------------------

with st.form("passenger_form"):

    st.subheader("Passenger Information")

    col1, col2 = st.columns(2)

    with col1:
        pclass = st.selectbox(
            "Passenger Class",
            [1, 2, 3]
        )

        sex = st.selectbox(
            "Gender",
            ["female", "male"]
        )

        age = st.number_input(
            "Age",
            min_value=0.0,
            max_value=100.0,
            value=25.0
        )

        sibsp = st.number_input(
            "Siblings / Spouses",
            min_value=0,
            max_value=10,
            value=0
        )

    with col2:
        parch = st.number_input(
            "Parents / Children",
            min_value=0,
            max_value=10,
            value=0
        )

        fare = st.number_input(
            "Ticket Fare",
            min_value=0.0,
            value=30.0
        )

        embarked = st.selectbox(
            "Port of Embarkation",
            ["S", "C", "Q"]
        )

    submitted = st.form_submit_button(
        "Predict Survival 🚀",
        use_container_width=True
    )

# -------------------------------
# PREDICTION
# -------------------------------

if submitted:

    input_data = pd.DataFrame({
        "Pclass": [pclass],
        "Sex": pd.Categorical(
            [sex], categories=["female", "male"]
        ),
        "Age": [age],
        "SibSp": [sibsp],
        "Parch": [parch],
        "Fare": [fare],
        "Embarked": pd.Categorical(
            [embarked], categories=["C", "Q", "S"]
        )
    })

    # Encode categorical variables
    input_data = pd.get_dummies(
        input_data,
        columns=["Sex", "Embarked"],
        drop_first=True,
        dtype=int
    )

    # Match the original training features
    input_data = input_data.reindex(
        columns=features,
        fill_value=0
    )

    # Predict class
    prediction = model.predict(input_data)[0]

    # Calculate probability
    probabilities = model.predict_proba(input_data)[0]

    class_index = list(model.classes_).index(1)
    survival_probability = probabilities[class_index] * 100

    non_survival_probability = 100 - survival_probability

    # -------------------------------
    # DISPLAY RESULTS
    # -------------------------------

    st.divider()

    st.subheader("Prediction Results")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Survival Probability",
            f"{survival_probability:.2f}%"
        )

    with col2:
        st.metric(
            "Non-Survival Probability",
            f"{non_survival_probability:.2f}%"
        )

    st.progress(
        int(round(survival_probability))
    )

    if prediction == 1:

        st.success(
            "🎉 The model predicts that this passenger would likely SURVIVE!"
        )

    else:

        st.error(
            "The model predicts that this passenger would likely NOT SURVIVE."
        )

    st.caption(
        "Note: This is a machine learning estimate, not a guarantee "
        "of an actual outcome."
    )

    # Passenger summary
    with st.expander("View Passenger Details"):

        st.write(f"Passenger Class: {pclass}")
        st.write(f"Gender: {sex}")
        st.write(f"Age: {age}")
        st.write(f"Siblings/Spouses: {sibsp}")
        st.write(f"Parents/Children: {parch}")
        st.write(f"Ticket Fare: {fare}")
        st.write(f"Embarked: {embarked}")
