import streamlit as st
import pandas as pd
import numpy as np

from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.callbacks import EarlyStopping

from data_utils import load_and_clean_timeseries
from model_utils import create_windows_multivariate
from evaluation_utils import evaluate_regression

from models.random_forest import train_random_forest
from models.lstm import build_lstm
from models.gru import build_gru
from models.arima import train_arima, forecast_arima


# --------------------------------
# Streamlit config
# --------------------------------
st.set_page_config(page_title="Automotive ML Algorithm Recommender")
st.title("🚗 AI-Based ML Algorithm Recommender (Time-Series)")


uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file is not None:

    raw_df = pd.read_csv(uploaded_file)
    st.subheader("Dataset Preview")
    st.dataframe(raw_df.head())

    time_col = st.selectbox("Select time column", raw_df.columns)

    index_cols = st.multiselect(
        "Select entity index column(s)",
        options=[c for c in raw_df.columns if c != time_col]
    )

    all_cols = [c for c in raw_df.columns if c != time_col]

    target_col = st.selectbox("Select target variable",all_cols)
    
    feature_cols = st.multiselect("Select input features",options=[c for c in all_cols if c != target_col])


    if st.button("Analyze & Recommend"):

        uploaded_file.seek(0)

        # --------------------------------
        # 1. Preprocessing
        # --------------------------------
        df = load_and_clean_timeseries(
            uploaded_file,
            time_col=time_col,
            index_cols=index_cols,
            selected_cols=feature_cols + [target_col]
        )

        # --------------------------------
        # 2. Windowing
        # --------------------------------
        WINDOW_SIZE = 10

        X, y = create_windows_multivariate(
            df,
            index_cols=index_cols,
            feature_cols=feature_cols,
            target_col=target_col,
            window_size=WINDOW_SIZE
        )

        split = int(0.8 * len(X))
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]

        results = []

        # --------------------------------
        # 3. Random Forest (baseline)
        # --------------------------------
        X_train_rf = X_train.reshape(X_train.shape[0], -1)
        X_test_rf = X_test.reshape(X_test.shape[0], -1)

        rf_model = train_random_forest(X_train_rf, y_train)
        y_pred_rf = rf_model.predict(X_test_rf)

        rf_rmse, rf_mae = evaluate_regression(y_test, y_pred_rf)
        results.append(("Random Forest", rf_rmse, rf_mae))

        # --------------------------------
        # 4. Scaling for LSTM / GRU
        # --------------------------------
        scaler = MinMaxScaler()

        n_samples, n_steps, n_features = X_train.shape

        X_train_2d = X_train.reshape(-1, n_features)
        X_test_2d = X_test.reshape(-1, n_features)

        X_train_scaled = scaler.fit_transform(X_train_2d)
        X_test_scaled = scaler.transform(X_test_2d)

        X_train_seq = X_train_scaled.reshape(n_samples, n_steps, n_features)
        X_test_seq = X_test_scaled.reshape(X_test.shape[0], n_steps, n_features)

        # --------------------------------
        # 5. LSTM
        # --------------------------------
        lstm_model = build_lstm((n_steps, n_features))
        val_split = int(0.8 * len(X_train_seq))
            
        X_tr, X_val = X_train_seq[:val_split], X_train_seq[val_split:]
        y_tr, y_val = y_train[:val_split], y_train[val_split:]
            
        lstm_model.fit(
            X_tr, y_tr,
            validation_data=(X_val, y_val),
            epochs=30,
            batch_size=32,
            callbacks=[EarlyStopping(patience=5, restore_best_weights=True)],
            verbose=0
        )
        y_pred_lstm = lstm_model.predict(X_test_seq).flatten()
        lstm_rmse, lstm_mae = evaluate_regression(y_test, y_pred_lstm)
        results.append(("LSTM", lstm_rmse, lstm_mae))

        # --------------------------------
        # 6. GRU
        # --------------------------------
        gru_model = build_gru((n_steps, n_features))

        gru_model.fit(
            X_tr, y_tr,
            validation_data=(X_val, y_val),
            epochs=30,
            batch_size=32,
            callbacks=[EarlyStopping(patience=5, restore_best_weights=True)],
            verbose=0
        )

        y_pred_gru = gru_model.predict(X_test_seq).flatten()
        gru_rmse, gru_mae = evaluate_regression(y_test, y_pred_gru)
        results.append(("GRU", gru_rmse, gru_mae))

        # --------------------------------
        # 7. ARIMA (CONDITIONAL)
        # --------------------------------
        use_arima = (
            len(index_cols) == 1 and
            len(feature_cols) == 1
        )

        if use_arima:
            try:
                # single entity, single target
                entities = df.index.get_level_values(0).unique()

                if len(entities) != 1:
                    st.info("ARIMA skipped: multiple entities detected.")
                else:
                    entity_key = entities[0]

                series = df.xs(entity_key)[target_col]

                split_idx = int(0.8 * len(series))
                train_series = series.iloc[:split_idx]
                test_series = series.iloc[split_idx:]

                arima_model = train_arima(train_series)
                y_pred_arima = forecast_arima(arima_model, len(test_series))

                arima_rmse, arima_mae = evaluate_regression(
                    test_series.values, y_pred_arima.values
                )
                results.append(("ARIMA", arima_rmse, arima_mae))

            except Exception:
                st.warning("ARIMA failed due to data assumptions.")
        else:
            st.info("ARIMA skipped: requires single-entity univariate time series.")

        # --------------------------------
        # 8. Results table
        # --------------------------------
        results_df = pd.DataFrame(
            results, columns=["Model", "RMSE", "MAE"]
        ).sort_values("RMSE")

        st.subheader("📊 Model Comparison")
        st.dataframe(results_df)

        # --------------------------------
        # 9. Recommendation + Explanation
        # --------------------------------
        best_model = results_df.iloc[0]["Model"]

        st.subheader("✅ Recommended Model")
        st.success(best_model)

        explanation = []

        if best_model in ["LSTM", "GRU"]:
            explanation.append(
                "The dataset exhibits temporal dependencies and benefits from sequence-based modeling."
            )
            explanation.append(
                "Recurrent neural networks can capture long-term patterns in multivariate telemetry data."
            )

        if best_model == "Random Forest":
            explanation.append(
                "The dataset shows limited sequential dependency, making tree-based regression sufficient."
            )

        if best_model == "ARIMA":
            explanation.append(
                "The data satisfies univariate and single-entity assumptions suitable for statistical forecasting."
            )

        st.subheader("🧠 Why this model was chosen")
        for line in explanation:
            st.write("- " + line)

