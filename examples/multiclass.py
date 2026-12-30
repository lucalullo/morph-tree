"""Train on supplied data with optional explicit estimator and resource settings."""
from morphtree import MorphTreeClassifier


def train(X_train, y_train, X_test, *, random_state=42, **model_options):
    model = MorphTreeClassifier(random_state=random_state, **model_options)
    model.fit(X_train, y_train)
    return model, model.predict(X_test)
