import joblib
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


X_train, X_test, y_train, y_test = joblib.load("train_test_data.pkl")


pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(kernel="rbf")),
])


search = GridSearchCV(
    pipeline,
    param_grid={
        "svm__C": [10, 30, 100, 300],
        "svm__gamma": ["scale", 0.01, 0.03, 0.1],
    },
    scoring="accuracy",
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
    n_jobs=-1,
)
search.fit(X_train, y_train)

predictions = search.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print("Best validation parameters:", search.best_params_)
print(f"Best validation accuracy: {search.best_score_ * 100:.2f}%")
print(f"Test accuracy: {accuracy * 100:.2f}%\n")
print("Classification Report:\n", classification_report(y_test, predictions))
print("Confusion Matrix:\n", confusion_matrix(y_test, predictions))

joblib.dump(search.best_estimator_, "models/svm_landmark_pipeline.pkl")
