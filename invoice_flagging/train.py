import joblib

from pathlib import Path

from sklearn.metrics import (
    make_scorer,
    f1_score
)

from sklearn.model_selection import GridSearchCV

from sklearn.ensemble import RandomForestClassifier


from data_preprocessing import (
    load_vendor_invoice_data,
    apply_labels,
    split_data,
    scale_features
)

from model_evaluation import (
    train_logistic_regression,
    train_decision_tree,
    train_random_forest,
    evaluate_model
)


def main():

    # IMPORTANT
    db_path = "../inventory.db"

    model_dir = Path("../models")

    model_dir.mkdir(exist_ok=True)

    # Load data
    df = load_vendor_invoice_data(db_path)

    # Apply labels
    df = apply_labels(df)

    features = [
        'invoice_quantity',
        'invoice_dollars',
        'Freight',
        'total_brands',
        'total_item_quantity',
        'days_po_to_invoice',
        'total_item_dollars'
    ]

    target = "flag_invoice"

    # Split
    X_train, X_test, y_train, y_test = split_data(
        df,
        features,
        target
    )

    # Scale
    X_train_scaled, X_test_scaled = scale_features(
        X_train,
        X_test
    )

    # Models
    lr_model = train_logistic_regression(
        X_train_scaled,
        y_train
    )

    dt_model = train_decision_tree(
        X_train,
        y_train
    )

    rf_model = train_random_forest(
        X_train,
        y_train
    )

    # Evaluation
    results = []

    results.append(
        evaluate_model(
            lr_model,
            X_test_scaled,
            y_test,
            "Logistic Regression"
        )
    )

    results.append(
        evaluate_model(
            dt_model,
            X_test,
            y_test,
            "Decision Tree Classifier"
        )
    )

    results.append(
        evaluate_model(
            rf_model,
            X_test,
            y_test,
            "Random Forest Classifier"
        )
    )

    # Hyperparameter tuning
    param_grid = {

        "n_estimators": [100, 200],

        "max_depth": [None, 4, 6],

        "min_samples_split": [2, 5],

        "min_samples_leaf": [1, 2],

        "criterion": ["gini", "entropy"]
    }

    scorer = make_scorer(f1_score)

    grid_search = GridSearchCV(
        estimator=RandomForestClassifier(
            random_state=42,
            n_jobs=-1
        ),
        param_grid=param_grid,
        scoring=scorer,
        cv=5,
        verbose=2,
        n_jobs=-1
    )

    grid_search.fit(X_train, y_train)

    tuned_rf = grid_search.best_estimator_

    print("\nBest Parameters:")

    print(grid_search.best_params_)

    print("\nBest F1 Score:")

    print(grid_search.best_score_)

    results.append(
        evaluate_model(
            tuned_rf,
            X_test,
            y_test,
            "Tuned Random Forest Classifier"
        )
    )

    # Best model
    best_model_info = max(
        results,
        key=lambda x: x["accuracy"]
    )

    best_model_name = best_model_info["model_name"]

    best_model = {

        "Logistic Regression": lr_model,

        "Decision Tree Classifier": dt_model,

        "Random Forest Classifier": rf_model,

        "Tuned Random Forest Classifier": tuned_rf

    }[best_model_name]

    # Save model
    model_path = model_dir / "invoice_risk_model.pkl"

    joblib.dump(
        best_model,
        model_path
    )

    print(f"\nBest model saved: {best_model_name}")

    print(f"Model path: {model_path}")


if __name__ == "__main__":

    main()