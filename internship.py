# Import required libraries
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

iris = load_iris()

# input data
X = iris.data

# Targe
y = iris.target


#dataset information
print("Feature Names:")
print(iris.feature_names)

print("\nTarget Names:")
print(iris.target_names)


# Splitting dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# Create the Decision Tree model
model = DecisionTreeClassifier()

# Train the model
model.fit(X_train, y_train)


# Predict the test data
y_pred = model.predict(X_test)


# Calculate the accuracy
accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", accuracy)


# Display the classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# New prediction
new_flower = [[5.1, 3.5, 1.4, 0.2]]

predicted_class = model.predict(new_flower)

print("\nPredicted Species:")
print(iris.target_names[predicted_class][0])