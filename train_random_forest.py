import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

x_train, x_test, y_train, y_test = joblib.load("train_test_data.pkl")

rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf_model.fit(x_train, y_train)

y_pred = rf_model.predict(x_test)

acc = accuracy_score(y_test, y_pred)
print("\n" + "="*40)
print(f"Random Forest Accuracy: {acc * 100:.2f}%")
print("="*40)

print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

joblib.dump(rf_model, 'models/rf_model.pkl')
print("\nModel saved as 'models/rf_model.pkl' successfully!")