from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from dataPreproccessing import X_train, y_train



def trainModel(
    criterion,
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    n_estimators=500,
    max_features="sqrt",
    class_weight="balanced",
    bootstrap=True,
    oob_score=False,     
    random_state=42
):

    rf_model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        criterion=criterion,
        class_weight=class_weight,
        bootstrap=bootstrap,
        oob_score=oob_score,
        n_jobs=-1,
        random_state=random_state
    )

    rf_model.fit(X_train, y_train)
    return rf_model



rf_gini = trainModel(
    criterion="gini",
    max_depth=5,
    min_samples_split=10,
    min_samples_leaf=4,
    n_estimators=300,
    max_features="sqrt",
    bootstrap=True
)


rf_entropy = trainModel(
    criterion="entropy",
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    n_estimators=600,
    max_features="sqrt",
    bootstrap=True
)



param_grid = {
    'criterion': ['gini', 'entropy'],
    'n_estimators': [200, 400, 700],
    'max_depth': [None, 5, 10, 15, 25],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'max_features': ['sqrt', 0.3, 0.5]
}

rf_base = RandomForestClassifier(
    class_weight='balanced',
    bootstrap=True,
    random_state=42,
    n_jobs=-1
)

grid_search = GridSearchCV(
    estimator=rf_base,
    param_grid=param_grid,
    cv=5,
    scoring='f1',
    n_jobs=-1,
    verbose=2,
    refit=True
)

grid_search.fit(X_train, y_train)
best_rf = grid_search.best_estimator_
best_rf_params = grid_search.best_params_
