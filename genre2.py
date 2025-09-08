import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score

# 1. Sample dataset: each sample is a set of keywords describing a movie
data = {
    'keywords': [
        'explosion fight hero',
        'guns chase villain',
        'joke funny clumsy',
        'awkward laugh silly',
        'battle war mission',
        'comedy prank laugh',
        'rescue soldier danger',
        'humor sarcasm laughter',
        'standup joke comedian',
        'spy action thriller'
    ],
    'genre': [
        'Action', 'Action', 'Comedy', 'Comedy', 'Action',
        'Comedy', 'Action', 'Comedy', 'Comedy', 'Action'
    ]
}

df = pd.DataFrame(data)

# 2. Extract features and target
X = df['keywords']          # Text features
y = df['genre']             # Target labels

# 3. Convert text into numerical features using TF-IDF
vectorizer = TfidfVectorizer()
X_tfidf = vectorizer.fit_transform(X)  # Result is a sparse matrix

# 4. Split into train and test sets
X_train, X_test, y_train, y_test, text_train, text_test = train_test_split(
    X_tfidf, y, X, test_size=0.3, random_state=42
)

# 5. Train the model
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

# 6. Predict and evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {accuracy:.2f}\n")

# 7. Show each prediction result: text, true label, predicted label, correct/incorrect
print("Test Results:\n" + "-" * 40)
for text, true_label, predicted_label in zip(text_test, y_test, y_pred):
    result = "✅ Correct" if true_label == predicted_label else "❌ Wrong"
    print(f"Input: '{text}'")
    print(f"  True Genre:      {true_label}")
    print(f"  Predicted Genre: {predicted_label}")
    print(f"  Result:          {result}\n")

# 8. Get input from user and predict
try:
    user_input = input("Enter some keywords describing a movie (e.g., 'explosion chase'): ").lower()
    user_vector = vectorizer.transform([user_input])
    prediction = model.predict(user_vector)
    print(f"\nPredicted genre for your input: {prediction[0]}")
except Exception as e:
    print(f"Error: {e}")
