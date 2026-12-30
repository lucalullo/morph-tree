"""Fit a single-target regressor and return the model and predictions."""
from morphtree import MorphTreeRegressor


def train(X_train, y_train, X_test, *, random_state=42, **model_options):
    model = MorphTreeRegressor(random_state=random_state, **model_options)
    model.fit(X_train, y_train)
    return model, model.predict(X_test)
