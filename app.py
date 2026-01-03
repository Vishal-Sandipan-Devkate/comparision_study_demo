import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# Page config
st.set_page_config(page_title="HR Attrition Model Comparison", layout="wide")

st.title("📊 HR Employee Attrition – Model Comparison App")

# Upload dataset
uploaded_file = st.file_uploader("Upload HR Attrition CSV file", type=["csv"])

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)
    st.subheader("📄 Dataset Preview")
    st.dataframe(data.head())

    # Encoding categorical columns
    data['Attrition'] = data['Attrition'].map({'Yes': 1, 'No': 0})
    data['BusinessTravel'] = data['BusinessTravel'].map({
        'Travel_Rarely': 0, 'Non-Travel': 1, 'Travel_Frequently': 2
    })
    data['Department'] = data['Department'].map({
        'Sales': 0, 'Research & Development': 1, 'Human Resources': 2
    })
    data['EducationField'] = data['EducationField'].map({
        'Life Sciences': 5, 'Medical': 4, 'Marketing': 3,
        'Technical Degree': 2, 'Human Resources': 1, 'Manager': 0
    })
    data['Gender'] = data['Gender'].map({'Female': 0, 'Male': 1})
    data['JobRole'] = data['JobRole'].map({
        'Sales Executive': 0, 'Research Scientist': 1,
        'Laboratory Technician': 2, 'Manufacturing Director': 3,
        'Healthcare Representative': 4, 'Manager': 5,
        'Sales Representative': 6, 'Research Director': 7,
        'Human Resources': 8
    })
    data['MaritalStatus'] = data['MaritalStatus'].map({
        'Single': 0, 'Married': 1, 'Divorced': 2
    })
    data['Over18'] = data['Over18'].map({'Y': 1, 'N': 0})
    data['OverTime'] = data['OverTime'].map({'No': 0, 'Yes': 1})

    # Fill missing values
    data.fillna(data.mode().iloc[0], inplace=True)

    # Split features and target
    X = data.drop('Attrition', axis=1)
    y = data['Attrition']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.5, random_state=42
    )

    # Scaling
    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    st.subheader("🤖 Model Training & Accuracy Comparison")

    results = {}

    # Linear Regression
    lin_model = LinearRegression()
    lin_model.fit(X_train, y_train)
    lin_pred = np.round(lin_model.predict(X_test))
    results["Linear Regression"] = accuracy_score(y_test, lin_pred) * 100

    # Logistic Regression
    log_model = LogisticRegression()
    log_model.fit(X_train_scaled, y_train)
    log_pred = log_model.predict(X_test_scaled)
    results["Logistic Regression"] = accuracy_score(y_test, log_pred) * 100

    # Decision Tree
    tree_model = DecisionTreeClassifier()
    tree_model.fit(X_train_scaled, y_train)
    tree_pred = tree_model.predict(X_test_scaled)
    results["Decision Tree"] = accuracy_score(y_test, tree_pred) * 100

    # Random Forest
    rf_model = RandomForestClassifier()
    rf_model.fit(X_train_scaled, y_train)
    rf_pred = rf_model.predict(X_test_scaled)
    results["Random Forest"] = accuracy_score(y_test, rf_pred) * 100

    # SVM
    svm_model = SVC()
    svm_model.fit(X_train_scaled, y_train)
    svm_pred = svm_model.predict(X_test_scaled)
    results["SVM"] = accuracy_score(y_test, svm_pred) * 100

    # Display results
    results_df = pd.DataFrame.from_dict(
        results, orient='index', columns=['Accuracy (%)']
    )

    st.dataframe(results_df.style.highlight_max(color="lightgreen"))

    st.bar_chart(results_df)

    st.success("✅ Model comparison completed successfully!")

else:
    st.info("⬆️ Please upload the HR Attrition CSV file to continue.")
