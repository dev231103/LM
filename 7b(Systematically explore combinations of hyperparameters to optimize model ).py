import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, train_test_split
from sklearn.metrics import accuracy_score

# Generate synthetic classification data
X, y = make_classification(
    n_samples=1000,
    n_features=10,
    n_informative=5,
    n_redundant=2,
    random_state=42
)

# Split data into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Base model
model = RandomForestClassifier(random_state=42)

# --- Grid Search ---
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [None, 10, 20, 30],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

grid_search = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    cv=5,
    n_jobs=-1,
    verbose=2,
    scoring='accuracy'
)
grid_search.fit(X_train, y_train)

print("Best parameters from Grid Search:", grid_search.best_params_)
best_model_grid = grid_search.best_estimator_

y_pred_grid = best_model_grid.predict(X_test)
grid_accuracy = accuracy_score(y_test, y_pred_grid)
print("Grid Search Model Accuracy:", grid_accuracy)

# --- Randomized Search ---
param_dist = {
    'n_estimators': [50, 100, 200, 300],
    'max_depth': [None, 10, 20, 30, 40],
    'min_samples_split': [2, 5, 10, 15],
    'min_samples_leaf': [1, 2, 4, 6]
}

random_search = RandomizedSearchCV(
    estimator=model,
    param_distributions=param_dist,
    n_iter=10,
    cv=5,
    n_jobs=-1,
    verbose=2,
    scoring='accuracy',
    random_state=42
)
random_search.fit(X_train, y_train)

print("Best parameters from Randomized Search:", random_search.best_params_)
best_model_random = random_search.best_estimator_

y_pred_random = best_model_random.predict(X_test)
random_accuracy = accuracy_score(y_test, y_pred_random)
print("Randomized Search Model Accuracy:", random_accuracy)
