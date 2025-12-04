#from logistic import lg_l1, lg_l2, best_lg
#from decision import dt_gini, dt_entropy, best_dt
from dataPreproccessing import X_test_scaled,X_test, y_test,S_test_scaled, S_test,t_test
from SVM import rbf_svc100, svm_best
#from RFA import rf_gini, rf_entropy, best_rf
#from adaboost import adaboost_gini, adaboost_entropy, best_adaboost
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
def evaluate_model(model, W_test,z_test):
    y_pred = model.predict(W_test)
    accuracy  = accuracy_score(z_test, y_pred)
    precision = precision_score(z_test, y_pred, zero_division= 0 )
    recall    = recall_score(z_test, y_pred, zero_division= 0 )
    f1        = f1_score(z_test, y_pred, zero_division= 0 )

    return {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    }
#print(f"LogisticRegression l1 results: {evaluate_model(lg_l1, X_test_scaled, y_test)}")
#print(f"LogisticRegression l2 results: {evaluate_model(lg_l2, X_test_scaled, y_test)}")
#print(f"bLogisticRegression with grid search results: {evaluate_model(best_lg, X_test_scaled, y_test)}")
#print(f"DecisionTree gini results: {evaluate_model(dt_gini, X_test, y_test)}")
#print(f"DecisionTree entropy results: {evaluate_model(dt_entropy, X_test, y_test)}")
#print(f"DecisionTree with grid search results: {evaluate_model(best_dt, X_test, y_test)}")
# print(f"RandomForest gini results: {evaluate_model(rf_gini, X_test, y_test)}")
# print(f"RandomForest entropy results: {evaluate_model(rf_entropy, X_test, y_test)}")
# print(f"RandomForest with grid search results: {evaluate_model(best_rf, X_test, y_test)}")
# print(f"AdaBoost gini results: {evaluate_model(adaboost_gini, X_test, y_test)}")
# print(f"AdaBoost entropy results: {evaluate_model(adaboost_entropy, X_test, y_test)}")
# print(f"AdaBoost with grid search results: {evaluate_model(best_adaboost, X_test, y_test)}")
print(f"SVM rbf kernel with C=100 results: {evaluate_model(rbf_svc100, S_test_scaled, t_test)}")
print(f"SVM with grid search results: {evaluate_model(svm_best, S_test_scaled, t_test)}")