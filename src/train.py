import json
import os
import joblib
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
def main():
os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)
iris = load_iris(as_frame=True)
df = iris.frame
df.to_csv("data/iris.csv", index=False)
X = df.drop(columns=["target"])
y = df["target"]
X_train, X_test, y_train, y_test = train_test_split(
X, y, test_size=0.2, random_state=42, stratify=y
)
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)
acc = accuracy_score(y_test, clf.predict(X_test))
joblib.dump(clf, "models/iris_rf.joblib")
with open("models/metrics.json", "w") as f:
json.dump({"accuracy": round(acc, 4)}, f, indent=2)
print(f"Training complete. Accuracy: {acc:.4f}")
if __name__ == "__main__":
main()
