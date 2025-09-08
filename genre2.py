import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score

# 1. Sample dataset: keywords describing a movie
data = {
    'keywords': [
        'explosion fight hero',
        'guns chase villain',
        'joke funny clumsy',
        'awkward laugh silly',
        'battle war mission',
        'comedy prank laugh',
        'rescue soldier danger',
        'humor sarcasm banana',
        'standup joke comedian',
        'spy action thriller'
    ],
    'genre': [
        'Action', 'Action', 'Comedy', 'Comedy', 'Action',
        'Comedy', 'Action', 'Comedy', 'Comedy', 'Action'
    ]
}

# 2. Load data into a DataFrame
df = pd.DataFrame(data)

# 3. Features (X) and target (y)
X = df['keywords']
y = df['genre']

# 4. Convert text to TF-IDF features
vectorizer = TfidfVectorizer()
X_tfidf = vectorizer.fit_transform(X)

# 5. Split into training and testing
X_train, X_test, y_train, y_test, text_train, text_test = train_test_split(
    X_tfidf, y, X, test_size=0.3, random_state=42
)

# 6. Train the classifier
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

# 7. Evaluate on the test set
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {accuracy:.2f}\n")

# 8. Print results with true/false indicator
print("Test Results:\n" + "-" * 40)
for original_text, true_genre, predicted_genre in zip(text_test, y_test, y_pred):
    result = "✅ Correct" if true_genre == predicted_genre else "❌ Wrong"
    print(f"Input Keywords:    '{original_text}'")
    print(f"  True Genre:      {true_genre}")
    print(f"  Predicted Genre: {predicted_genre}")
    print(f"  Result:          {result}\n")

# 9. User input as a set of keywords
try:
    user_input = input("Enter a set of words describing a movie (e.g., 'fight mission hero'): ").lower().strip()
    
    # Vectorize user input using the same vectorizer
    user_vector = vectorizer.transform([user_input])
    
    # Predict genre
    prediction = model.predict(user_vector)
    print(f"\nPredicted genre for your input: {prediction[0]}")
except Exception as e:
    print(f"Error: {e}")
