import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# load dataset
df = pd.read_csv("IMDB Dataset.csv")

# features and labels
X = df["review"]
y = df["sentiment"]

# convert text to numbers
vectorizer = TfidfVectorizer(stop_words="english")
X_vec = vectorizer.fit_transform(X)

# split data
X_train, X_test, y_train, y_test = train_test_split(X_vec, y, test_size=0.2)

# train model
model = LogisticRegression()
model.fit(X_train, y_train)

# test accuracy
accuracy = model.score(X_test, y_test)

print("Model accuracy:", accuracy)