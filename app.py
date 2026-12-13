
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score


# 1. App title
st.title("House Price Prediction")

st.write("Enter the details of your house to predict its price.")


# 2. Take input from the user
area = st.number_input(
    "House Area (in sq. ft.)",
    min_value=100,
    max_value=10000,
    value=1000
)

bedrooms = st.number_input(
    "Number of Bedrooms",
    min_value=1,
    max_value=10,
    value=2
)


# 3. Load the dataset
data = pd.read_csv("data.csv")


# 4. Display the dataset
st.subheader("Our Housing Dataset")
st.dataframe(data)


# 5. Prediction button
if st.button("Predict Price"):

    # 6. Separate inputs (X) and output (y)
    X = data[["area", "bedrooms"]]
    y = data["price"]


    # 7. Split dataset into training and testing data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )


    # 8. Create the Linear Regression model
    model = LinearRegression()


    # 9. Train the model
    model.fit(X_train, y_train)


    # 10. Test the model using unseen data
    y_pred = model.predict(X_test)

    st.subheader("Model Testing")

    results = pd.DataFrame({
        "Actual Price": y_test.values,
        "Predicted Price": y_pred
    })

    st.dataframe(results)
        # Actual vs Predicted Price Graph
    st.subheader("Actual vs Predicted Prices")

    fig, ax = plt.subplots()

    # Plot actual and predicted prices
    ax.scatter(y_test, y_pred)

    # Draw a line representing perfect predictions
    minimum = min(y_test.min(), y_pred.min())
    maximum = max(y_test.max(), y_pred.max())

    ax.plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle="--"
    )

    # Label the graph
    ax.set_xlabel("Actual Prices (Lakhs)")
    ax.set_ylabel("Predicted Prices (Lakhs)")
    ax.set_title("Actual vs Predicted House Prices")

    ax.grid(True)

    # Display graph in Streamlit
    st.pyplot(fig)

    plt.close(fig)

    # 11. Calculate MAE
    mae = mean_absolute_error(y_test, y_pred)


    # 12. Calculate R2 Score
    r2 = r2_score(y_test, y_pred)


    # 13. Display model performance
    st.subheader("Model Performance")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            label="Mean Absolute Error",
            value=f"₹{mae:.2f} Lakhs"
        )

    with col2:
        st.metric(
            label="R² Score",
            value=f"{r2:.2f}"
        )


    # 14. Prepare new house details
    new_house = pd.DataFrame({
        "area": [area],
        "bedrooms": [bedrooms]
    })


    # 15. Predict new house price
    predicted_price = model.predict(new_house)


    # 16. Display predicted price
    st.subheader("Your House Price Prediction")

    st.success(
        f"Predicted House Price: ₹{predicted_price[0]:.2f} Lakhs"
    )
