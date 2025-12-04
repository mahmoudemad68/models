from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from dataPreproccessing import S_train_scaled, t_train

rbf_svc100=SVC(kernel='rbf', C=100, gamma='auto',class_weight='balanced', random_state=42)
rbf_svc100.fit(S_train_scaled, t_train)
svc=SVC(class_weight='balanced', random_state=42)

parameters = [ {'C':[1, 10, 100, 1000], 'kernel':['linear']},
               {'C':[1, 10, 100, 1000], 'kernel':['rbf'], 'gamma':[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]},
               {'C':[1, 10, 100, 1000], 'kernel':['poly'], 'degree': [2,3,4] ,'gamma':[0.01,0.02,0.03,0.04,0.05]}
              ]

grid_search = GridSearchCV(estimator = svc,
                           param_grid = parameters,
                           scoring = 'accuracy',
                           cv = 5,
                           verbose=0)


grid_search.fit(S_train_scaled, t_train)
svm_best = grid_search.best_estimator_
svm_best_params = grid_search.best_params_
