from xgboost import XGBRegressor


def train_xgboost(X_train, y_train,
                  n_estimators=200,
                  learning_rate=0.05,
                  max_depth=6,
                  subsample=0.8,
                  colsample_bytree=0.8,
                  random_state=42):

    model = XGBRegressor(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        objective="reg:squarederror",
        n_jobs=2,
        random_state=random_state
    )

    model.fit(X_train, y_train)
    return model
