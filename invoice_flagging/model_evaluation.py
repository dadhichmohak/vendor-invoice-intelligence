from sklearn.linear_model import LogisticRegression

from sklearn.tree import DecisionTreeClassifier

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report
)


def train_logistic_regression(X_train, y_train):

    model = LogisticRegression(
        random_state=42,
        max_iter=1000
    )

    model.fit(X_train, y_train)

    return model


def train_decision_tree(X_train, y_train):

    model = DecisionTreeClassifier(
        random_state=42
    )

    model.fit(X_train, y_train)

    return model


def train_random_forest(X_train, y_train):

    model = RandomForestClassifier(
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    return model


def evaluate_model(model, X_test, y_test, model_name):

    pred = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        pred
    )

    print("\n" + "="*60)

    print(f"{model_name} Performance")

    print("="*60)

    print(f"\nAccuracy : {accuracy:.2f}")

    print("\nClassification Report:\n")

    print(classification_report(
        y_test,
        pred
    ))

    return {
        "model_name": model_name,
        "accuracy": accuracy
    }