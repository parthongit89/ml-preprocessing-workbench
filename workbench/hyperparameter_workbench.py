import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.linear_model import LogisticRegression, SGDRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR


class HyperparameterWorkbench:
    def __init__(self, random_state: int = 42, cv: int = 5):
        self.random_state = random_state
        self.cv = cv
        self.last_results_df = None
        self.best_params_ = None
        self.best_estimator_ = None

    def tune(
        self,
        model_name: str,
        X_train,
        y_train,
        scoring: str = None,
        # --- True/False Feature Toggles ---
        tune_depth: bool = True,            # Decision Tree: max_depth
        tune_samples_split: bool = True,    # Decision Tree: min_samples_split
        tune_samples_leaf: bool = True,     # Decision Tree: min_samples_leaf
        tune_ccp_alpha: bool = False,       # Decision Tree: post-pruning ccp_alpha
        tune_criterion: bool = False,       # Decision Tree: gini/entropy or squared_error/friedman_mse
        tune_regularization: bool = True,   # LogisticRegression (C) / SGDRegressor (alpha)
        tune_neighbors: bool = True,        # KNN: n_neighbors & weights
        tune_smoothing: bool = True,        # Naive Bayes: var_smoothing / alpha
        tune_kernel: bool = True,           # SVM: kernel (linear, rbf, poly)
        tune_gamma: bool = True,            # SVM: gamma (scale, auto, 0.01, 0.1, 1)
        custom_grid: dict = None,           # Optional manual override
        top_n: int = 5                      # Kitne top combinations list karne hain
    ):
        model_name = model_name.lower().strip()
        param_grid = {}

        # 1. Decision Tree Classifier
        if model_name == "dt_clf":
            base_model = DecisionTreeClassifier(random_state=self.random_state)
            scoring = scoring or "accuracy"
            if tune_depth:
                param_grid["max_depth"] = [2, 3, 4, 5, 7, 10, None]
            if tune_samples_split:
                param_grid["min_samples_split"] = [2, 10, 15, 20, 30]
            if tune_samples_leaf:
                param_grid["min_samples_leaf"] = [1, 5, 10, 20]
            if tune_ccp_alpha:
                path = DecisionTreeClassifier(random_state=self.random_state).cost_complexity_pruning_path(X_train, y_train)
                alphas = sorted(set([round(a, 5) for a in path.ccp_alphas if a >= 0]))
                param_grid["ccp_alpha"] = alphas[::max(1, len(alphas)//8)]  # max 8 clean alphas
            if tune_criterion:
                param_grid["criterion"] = ["gini", "entropy"]

        # 2. Decision Tree Regressor
        elif model_name == "dt_reg":
            base_model = DecisionTreeRegressor(random_state=self.random_state)
            scoring = scoring or "r2"
            if tune_depth:
                param_grid["max_depth"] = [2, 3, 5, 7, 10, None]
            if tune_samples_split:
                param_grid["min_samples_split"] = [2, 10, 20, 30]
            if tune_samples_leaf:
                param_grid["min_samples_leaf"] = [1, 5, 10, 20, 30]
            if tune_ccp_alpha:
                path = DecisionTreeRegressor(random_state=self.random_state).cost_complexity_pruning_path(X_train, y_train)
                alphas = sorted(set([round(a, 4) for a in path.ccp_alphas if a >= 0]))
                param_grid["ccp_alpha"] = alphas[::max(1, len(alphas)//8)]
            if tune_criterion:
                param_grid["criterion"] = ["squared_error", "friedman_mse"]

        # 3. Logistic Regression
        elif model_name == "logreg":
            base_model = LogisticRegression(max_iter=1000, random_state=self.random_state)
            scoring = scoring or "accuracy"
            if tune_regularization:
                param_grid["C"] = [0.01, 0.1, 1.0, 10.0, 50.0]
                param_grid["penalty"] = ["l2"]

        # 4. SGD Linear Regressor
        elif model_name == "sgd_reg":
            base_model = SGDRegressor(max_iter=1000, random_state=self.random_state)
            scoring = scoring or "r2"
            if tune_regularization:
                param_grid["alpha"] = [0.0001, 0.001, 0.01, 0.1]
                param_grid["eta0"] = [0.001, 0.01, 0.05]

        # 5. KNN Classifier / Regressor
        elif model_name in ["knn_clf", "knn_reg"]:
            base_model = KNeighborsClassifier() if model_name == "knn_clf" else KNeighborsRegressor()
            scoring = scoring or ("accuracy" if model_name == "knn_clf" else "r2")
            if tune_neighbors:
                param_grid["n_neighbors"] = [3, 5, 7, 11, 15, 21]
                param_grid["weights"] = ["uniform", "distance"]
                param_grid["p"] = [1, 2]

        # 6. Naive Bayes (Gaussian / Multinomial)
        elif model_name == "gnb":
            base_model = GaussianNB()
            scoring = scoring or "accuracy"
            if tune_smoothing:
                param_grid["var_smoothing"] = [1e-11, 1e-9, 1e-7, 1e-5, 1e-3]

        elif model_name == "mnb":
            base_model = MultinomialNB()
            scoring = scoring or "accuracy"
            if tune_smoothing:
                param_grid["alpha"] = [0.1, 0.5, 1.0, 2.0, 5.0]

        # 7. Support Vector Classifier / Regressor (with StandardScaler inside Pipeline)
        elif model_name in ["svc", "svr"]:
            est = SVC(random_state=self.random_state) if model_name == "svc" else SVR()
            step_name = model_name
            base_model = Pipeline([("scaler", StandardScaler()), (step_name, est)])
            scoring = scoring or ("f1_macro" if model_name == "svc" else "r2")
            if tune_kernel:
                param_grid[f"{step_name}__kernel"] = ["linear", "rbf", "poly"]
            if tune_regularization:
                param_grid[f"{step_name}__C"] = [0.1, 1, 10, 100]
            if tune_gamma:
                param_grid[f"{step_name}__gamma"] = ["scale", "auto", 0.01, 0.1, 1]

        else:
            raise ValueError(f"Unsupported model_name: {model_name}")

        # Custom grid override (agar tum apni values pass karo)
        if custom_grid:
            param_grid.update(custom_grid)

        # Agar saare flags False kar diye toh default parameters return karo
        if not param_grid:
            base_model.fit(X_train, y_train)
            self.best_params_ = {}
            self.best_estimator_ = base_model
            return {}, pd.DataFrame([{"params": "Default (No tuning enabled)", "cv_score": None}])

        grid = GridSearchCV(
            estimator=base_model,
            param_grid=param_grid,
            cv=self.cv,
            scoring=scoring,
            return_train_score=True,
            n_jobs=-1
        )
        grid.fit(X_train, y_train)

        self.best_params_ = grid.best_params_
        self.best_estimator_ = grid.best_estimator_

        # Leaderboard DataFrame (Train vs CV Score taaki overfitting khud dekh sako)
        results = pd.DataFrame(grid.cv_results_)
        leaderboard = results[["params", "mean_train_score", "mean_test_score", "std_test_score"]].copy()
        leaderboard["overfit_gap"] = (leaderboard["mean_train_score"] - leaderboard["mean_test_score"]).round(4)
        leaderboard["mean_train_score"] = leaderboard["mean_train_score"].round(4)
        leaderboard["mean_test_score"] = leaderboard["mean_test_score"].round(4)
        leaderboard["std_test_score"] = leaderboard["std_test_score"].round(4)
        leaderboard = leaderboard.sort_values(by="mean_test_score", ascending=False).head(top_n).reset_index(drop=True)

        self.last_results_df = leaderboard
        return self.best_params_, leaderboard