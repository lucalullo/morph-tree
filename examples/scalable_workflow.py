"""MorphTree 2.2.0 tabular workflow. Importing does not train.

Install with pip install morphtree. See docs/INSTALLATION.md for supported profiles.
Callers provide their training data and matching prediction features.
The returned model retains evolution, final default Optuna, and full-input refit.
Normal fit uses operators='auto', with applicability checks and rollback.
"""
from morphtree import MorphTreeClassifier, MorphTreeRegressor


def train_classifier(X, y, test):
    model = MorphTreeClassifier(random_state=42)
    model.fit(X, y)
    return model, model.predict(test)


def train_regressor(X, y, test):
    model = MorphTreeRegressor(random_state=42)
    model.fit(X, y)
    return model, model.predict(test)


def save_and_reload(model, path):
    """Keep every genuine retained variant and verify the saved file on loading."""
    checksum = model.save(path)
    return type(model).load(path, sha256=checksum)


def inspect_model(model):
    return {
        'program': model.get_algorithm_program(),
        'recipe': model.get_recipe(),
        'genealogy': model.get_mutation_history(),
        'variants': model.available_variants(),
        'cost': model.cost_report(),
    }


def export_predictor_and_algorithm(model, predictor_path, algorithm_path):
    """Export existing weights and the qualified frozen learning implementation.

    This function performs no training. The generated algorithm uses NumPy and
    the standard library, without MorphTree or Optuna. Unsupported/unqualified
    programs raise ValueError from export_algorithm; the gate is not bypassed.
    """
    predictor = model.export_python(predictor_path)
    algorithm = model.export_algorithm(algorithm_path)
    return {'predictor': predictor, 'algorithm': algorithm}
