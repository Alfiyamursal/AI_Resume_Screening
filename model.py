import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

data = pd.read_csv("dataset/resumes.csv")

X = data["Resume"]
y = data["Category"]

tfidf = TfidfVectorizer(stop_words='english')

X = tfidf.fit_transform(X)

X_train,X_test,y_train,y_test = train_test_split(
    X,y,test_size=0.2,random_state=42
)

model = MultinomialNB()

model.fit(X_train,y_train)

pickle.dump(model,open("models/classifier.pkl","wb"))
pickle.dump(tfidf,open("models/tfidf.pkl","wb"))

print("Model Saved")
pickle.dump(model, open("models/classifier.pkl", "wb"))