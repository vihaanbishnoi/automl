from sklearn.linear_model import LinearRegression, Ridge, Lasso


def train_linear_regression(X_train, y_train):
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model


def train_ridge_regression(X_train, y_train, alpha=1.0):
    model = Ridge(alpha=alpha)
    model.fit(X_train, y_train)
    return model


def train_lasso_regression(X_train, y_train, alpha=0.001):
    model = Lasso(alpha=alpha, max_iter=5000)
    model.fit(X_train, y_train)
    return model
