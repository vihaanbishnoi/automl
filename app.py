import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
from tensorflow.keras.callbacks import EarlyStopping
from xgboost import XGBRegressor
from sklearn.linear_model import Ridge, Lasso



from data_utils import load_and_clean_timeseries
from model_utils import create_windows_multivariate
from evaluation_utils import evaluate_regression


# ML / DL models
from models.random_forest import train_random_forest
from models.lstm import build_lstm
from models.gru import build_gru
from models.cnn1d import build_cnn1d
from models.arima import train_arima, forecast_arima




# --------------------------------
# Streamlit config
# --------------------------------
st.set_page_config(page_title="Automotive AI Algorithm Recommender")
st.title("🚗 AI-Based Algorithm Recommender (Time-Series)")


uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])




if uploaded_file is not None:


   # --------------------------------
   # Preview
   # --------------------------------
   raw_df = pd.read_csv(uploaded_file)
   st.subheader("Dataset Preview")
   st.dataframe(raw_df.head())


   # --------------------------------
   # Time column
   # --------------------------------
   time_col = st.selectbox("Select time column", raw_df.columns)


   # --------------------------------
   # Entity configuration
   # --------------------------------
   st.subheader("Entity Configuration")


   entity_type = st.radio(
       "Select dataset type",
       options=["Single Entity", "Multiple Entities"]
   )


   if entity_type == "Multiple Entities":
       index_cols = st.multiselect(
           "Select entity index column(s)",
           options=[c for c in raw_df.columns if c != time_col]
       )


       if len(index_cols) == 0:
           st.warning("Please select at least one index column.")
           st.stop()
   else:
       index_cols = []


   # --------------------------------
   # Target & Feature Selection
   # --------------------------------
   st.subheader("Target & Feature Selection")


   numeric_cols = raw_df.select_dtypes(include=["number"]).columns.tolist()
   numeric_cols = [
       c for c in numeric_cols
       if c != time_col and c not in index_cols
   ]


   if len(numeric_cols) < 2:
       st.error("Dataset must contain at least two numeric columns.")
       st.stop()


   target_col = st.selectbox(
       "Select target variable (numeric)",
       numeric_cols
   )


   feature_cols = st.multiselect(
       "Select input features (numeric only)",
       options=[c for c in numeric_cols if c != target_col]
   )


   if len(feature_cols) == 0:
       st.warning("Please select at least one input feature.")
       st.stop()


   # --------------------------------
   # Run models
   # --------------------------------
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

       # ============================================================
        # Linear Regression (Baseline)
        # ============================================================
       X_train_lr = X_train.reshape(X_train.shape[0], -1)
       X_test_lr = X_test.reshape(X_test.shape[0], -1)

       lr_model = LinearRegression()
       lr_model.fit(X_train_lr, y_train)

       y_pred_lr = lr_model.predict(X_test_lr)

       results.append(
        ("Linear Regression", *evaluate_regression(y_test, y_pred_lr))
    )
       
        # ============================================================
    # Ridge Regression
    # ============================================================
       X_train_ridge = X_train.reshape(X_train.shape[0], -1)
       X_test_ridge = X_test.reshape(X_test.shape[0], -1)

       ridge_model = Ridge(alpha=1.0)
       ridge_model.fit(X_train_ridge, y_train)

       y_pred_ridge = ridge_model.predict(X_test_ridge)

       results.append(
        ("Ridge Regression", *evaluate_regression(y_test, y_pred_ridge))
    )


    # ============================================================
    # Lasso Regression
    # ============================================================
       lasso_model = Lasso(alpha=0.001, max_iter=5000)
       lasso_model.fit(X_train_ridge, y_train)

       y_pred_lasso = lasso_model.predict(X_test_ridge)

       results.append(
        ("Lasso Regression", *evaluate_regression(y_test, y_pred_lasso))
    )

            # ============================================================
        # XGBoost Regressor
        # ============================================================
       X_train_xgb = X_train.reshape(X_train.shape[0], -1)
       X_test_xgb = X_test.reshape(X_test.shape[0], -1)

       xgb_model = XGBRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            n_jobs=2,
            random_state=42
        )

       xgb_model.fit(X_train_xgb, y_train)

       y_pred_xgb = xgb_model.predict(X_test_xgb)

       results.append(
            ("XGBoost", *evaluate_regression(y_test, y_pred_xgb))
        )

       # ============================================================
       # Random Forest (Baseline ML)
       # ============================================================
       X_train_rf = X_train.reshape(X_train.shape[0], -1)
       X_test_rf = X_test.reshape(X_test.shape[0], -1)


       rf_model = train_random_forest(X_train_rf, y_train)
       y_pred_rf = rf_model.predict(X_test_rf)


       results.append(
           ("Random Forest", *evaluate_regression(y_test, y_pred_rf))
       )


       # ============================================================
       # Scale INPUTS (X) for DL
       # ============================================================
       x_scaler = MinMaxScaler()


       n_samples, n_steps, n_features = X_train.shape


       X_train_2d = X_train.reshape(-1, n_features)
       X_test_2d = X_test.reshape(-1, n_features)


       X_train_scaled = x_scaler.fit_transform(X_train_2d)
       X_test_scaled = x_scaler.transform(X_test_2d)


       X_train_seq = X_train_scaled.reshape(n_samples, n_steps, n_features)
       X_test_seq = X_test_scaled.reshape(X_test.shape[0], n_steps, n_features)


       # --------------------------------
       # Train / Validation split
       # --------------------------------
       val_split = int(0.8 * len(X_train_seq))
       X_tr, X_val = X_train_seq[:val_split], X_train_seq[val_split:]
       y_tr, y_val = y_train[:val_split], y_train[val_split:]


       # --------------------------------
       # Scale TARGET (y)
       # --------------------------------
       y_scaler = MinMaxScaler()


       y_tr_scaled = y_scaler.fit_transform(y_tr.reshape(-1, 1)).flatten()
       y_val_scaled = y_scaler.transform(y_val.reshape(-1, 1)).flatten()


       callbacks = [EarlyStopping(patience=5, restore_best_weights=True)]


       # ============================================================
       # LSTM
       # ============================================================
       lstm_model = build_lstm((n_steps, n_features))
       lstm_model.fit(
           X_tr, y_tr_scaled,
           validation_data=(X_val, y_val_scaled),
           epochs=30,
           batch_size=32,
           callbacks=callbacks,
           verbose=0
       )


       y_pred = y_scaler.inverse_transform(
           lstm_model.predict(X_test_seq)
       ).flatten()


       results.append(
           ("LSTM", *evaluate_regression(y_test, y_pred))
       )


       # ============================================================
       # GRU
       # ============================================================
       gru_model = build_gru((n_steps, n_features))
       gru_model.fit(
           X_tr, y_tr_scaled,
           validation_data=(X_val, y_val_scaled),
           epochs=30,
           batch_size=32,
           callbacks=callbacks,
           verbose=0
       )


       y_pred = y_scaler.inverse_transform(
           gru_model.predict(X_test_seq)
       ).flatten()


       results.append(
           ("GRU", *evaluate_regression(y_test, y_pred))
       )


       # ============================================================
       # 1D CNN
       # ============================================================
       cnn_model = build_cnn1d((n_steps, n_features))
       cnn_model.fit(
           X_tr, y_tr_scaled,
           validation_data=(X_val, y_val_scaled),
           epochs=30,
           batch_size=32,
           callbacks=callbacks,
           verbose=0
       )


       y_pred = y_scaler.inverse_transform(
           cnn_model.predict(X_test_seq)
       ).flatten()


       results.append(
           ("1D CNN", *evaluate_regression(y_test, y_pred))
       )


       # ============================================================
       # ARIMA (Conditional)
       # ============================================================
       use_arima = (
           len(feature_cols) == 1 and
           len(index_cols) <= 1
       )


       if use_arima:
           try:
               if index_cols:
                   entities = df.index.get_level_values(0).unique()
                   if len(entities) != 1:
                       raise ValueError
                   series = df.xs(entities[0])[target_col]
               else:
                   series = df[target_col]


               split_idx = int(0.8 * len(series))
               train_series = series.iloc[:split_idx]
               test_series = series.iloc[split_idx:]


               arima_model = train_arima(train_series)
               y_pred_arima = forecast_arima(
                   arima_model, len(test_series)
               )


               results.append(
                   ("ARIMA", *evaluate_regression(
                       test_series.values,
                       y_pred_arima.values
                   ))
               )
           except Exception:
               st.info("ARIMA skipped due to data assumptions.")
       else:
           st.info("ARIMA skipped: requires single-entity univariate series.")

        


       # ============================================================
       # Results
       # ============================================================
       results_df = pd.DataFrame(
           results, columns=["Model", "RMSE", "MAE"]
       ).sort_values("RMSE")

       # -------------------------------
# RMSE & MAE Table
# -------------------------------
       st.subheader("📋 Model Error Comparison (RMSE & MAE)")
       st.dataframe(
    results_df.style.format({"RMSE": "{:.4f}", "MAE": "{:.4f}"}),
    use_container_width=True
)

# RMSE & MAE Graph
       st.subheader("MAE VS RMSE Model Comparison")

       models = results_df["Model"]
       rmse = results_df["RMSE"]
       mae = results_df["MAE"]

       x = np.arange(len(models))   # label locations
       width = 0.35                 # bar width

       fig, ax = plt.subplots(figsize=(9, 4))

       ax.bar(x - width/2, rmse, width, label="RMSE")
       ax.bar(x + width/2, mae, width, label="MAE")

       ax.set_ylabel("Error Value")
       ax.set_title("Model Error Comparison")
       ax.set_xticks(x)
       ax.set_xticklabels(models, rotation=30)
       ax.legend()

       st.pyplot(fig)

       


       st.subheader("✅ Recommended Model")
       st.success(results_df.iloc[0]["Model"])
