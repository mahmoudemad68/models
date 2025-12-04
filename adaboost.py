from dataPreproccessing import X_train, y_train
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.model_selection import GridSearchCV

def trainModel(base_estimator, n_estimators=50, learning_rate=1.0):
    ada_boost = AdaBoostClassifier(
        estimator=base_estimator,
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        random_state=42
    )
    ada_boost.fit(X_train, y_train)
    return ada_boost

adaboost_gini = trainModel(DecisionTreeClassifier(criterion="gini",random_state=42,class_weight="balanced" ), n_estimators=50, learning_rate=1.0)
adaboost_entropy = trainModel(DecisionTreeClassifier(criterion="entropy",random_state=42,class_weight="balanced" ), n_estimators=65, learning_rate=0.5)

param_grid = {
    'estimator': [
        DecisionTreeClassifier(criterion="gini", random_state=4,class_weight="balanced" ),
        DecisionTreeClassifier(criterion="entropy", random_state=42,class_weight="balanced" )
    ],
    'n_estimators': [50, 100, 200],
    'learning_rate': [0.1, 0.5, 1.0]
}

grid_search = GridSearchCV(
    AdaBoostClassifier(random_state=42),
    param_grid,
    cv=5,
    scoring='f1',
    n_jobs=-1
)
grid_search.fit(X_train, y_train)
best_adaboost = grid_search.best_estimator_
best_adaboost_params = grid_search.best_params_