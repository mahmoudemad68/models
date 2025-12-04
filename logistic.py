from dataPreproccessing import X_train_scaled_res, y_train_scaled_res
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

param_data= { "model":"LogisticRegression","test_size_data":0.3 , "random_state_data":42 
             ,"penalty":["l1",'l2'],'solver':['liblinear','lbfgs',"saga"],'max_iter':5000}
lg_l1 = LogisticRegression(penalty=param_data["penalty"][0],
 solver=param_data["solver"][2], max_iter=param_data["max_iter"])
lg_l1.fit(X_train_scaled_res, y_train_scaled_res)

lg_l2 = LogisticRegression(penalty=param_data["penalty"][1], solver=param_data["solver"][2], 
 max_iter=param_data["max_iter"])
lg_l2.fit(X_train_scaled_res, y_train_scaled_res)
pipe_lr = Pipeline([
    ('lr', LogisticRegression(max_iter=5000))
])

# Parameter grid
param_grid_lr = {
    'lr__C': [0.001, 0.01, 0.1, 1, 10],
    'lr__penalty': ['l1', 'l2', 'elasticnet'],
    'lr__solver': ['saga'],              # only solver supporting l1 + elasticnet
    'lr__l1_ratio': [0, 0.5, 1]          # only used with elasticnet
}

# Grid search
lg_grid = GridSearchCV(
    pipe_lr,
    param_grid_lr,
    cv=5,
    scoring='f1',
    n_jobs=-1
)

lg_grid.fit(X_train_scaled_res, y_train_scaled_res)
best_lg = lg_grid.best_estimator_
params=lg_grid.best_params_ 
print(f' best parameters: : {params}')
