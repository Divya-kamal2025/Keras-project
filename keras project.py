import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# ----------------------------------
# Load dataset
# ----------------------------------
file_path = r"C:\Users\raj\Documents\imdb-movies-dataset.csv"
df = pd.read_csv(file_path)

print("\n Dataset loaded")
print("\n Columns:")
for i, col in enumerate(df.columns):
    print(f"{i} -> {col}")

# ----------------------------------
# Select columns manually (SAFE)
# ----------------------------------
text_index = int(input("\nEnter TEXT column number: "))
label_index = int(input("Enter LABEL column number: "))

text_col = df.columns[text_index]
label_col = df.columns[label_index]

# ----------------------------------
# Keep only selected columns
# ----------------------------------
df = df[[text_col, label_col]].dropna()

print("\nRows after cleaning:", len(df))
if len(df) == 0:
    raise ValueError("Dataset empty! Choose correct sentiment column.")

# ----------------------------------
# Handle sentiment labels
# ----------------------------------
# Case 1: Text sentiment (positive/negative)
if df[label_col].dtype == 'object':
    df[label_col] = df[label_col].str.lower()
    df = df[df[label_col].isin(['positive', 'negative'])]
    df[label_col] = df[label_col].map({'positive': 1, 'negative': 0})

# Case 2: Numeric rating (convert to sentiment)
else:
    # Example: rating >= 7 → positive, else negative
    df[label_col] = df[label_col].astype(float)
    df[label_col] = df[label_col].apply(lambda x: 1 if x >= 7 else 0)

print("Rows after label processing:", len(df))
if len(df) == 0:
    raise ValueError("No valid sentiment values found!")

# ----------------------------------
# Features & Labels
# ----------------------------------
X = df[text_col].astype(str)
y = df[label_col].astype(int)

# ----------------------------------
# Train-Test Split
# ----------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ----------------------------------
# Vectorization
# ----------------------------------
vectorizer = TfidfVectorizer(max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# ----------------------------------
# Train model
# ----------------------------------
model = LogisticRegression(max_iter=1000)
model.fit(X_train_vec, y_train)

# ----------------------------------
# Evaluate
# ----------------------------------
accuracy = accuracy_score(y_test, model.predict(X_test_vec))
print("\n Model Accuracy:", accuracy)

# ----------------------------------
# Test custom review
# ----------------------------------
review = ["This movie was absolutely fantastic"]
review_vec = vectorizer.transform(review)
prediction = model.predict(review_vec)

print("Prediction:", "Positive" if prediction[0] == 1 else "Negative")
