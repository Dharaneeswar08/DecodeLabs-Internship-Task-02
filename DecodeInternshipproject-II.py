from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

iris = load_iris()

X = iris.data
y = iris.target

X_train, X_test , y_train , y_test = train_test_split(
    X , y , test_size = 0.2 , random_state = 42
)

model = DecisionTreeClassifier()

model.fit(X_train , y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test , y_pred)

print("\nIRIS FLOWER CLASSIFICATION USING DECISION TREE CLASSIFIER")
print("Predicted classes:", y_pred)
print("Actual classes:", y_test)
print("\nAccuracy of the Decision Tree Classifier: {:.2f}%".format(accuracy * 100))

print("\nFlower Types")
flowers = iris.target_names
print("0=",flowers[0])
print("1=",flowers[1])
print("2=",flowers[2])