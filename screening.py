import pickle

model = pickle.load(open("models/classifier.pkl","rb"))
tfidf = pickle.load(open("models/tfidf.pkl","rb"))

def predict_resume(text):

    vector = tfidf.transform([text])

    prediction = model.predict(vector)

    return prediction[0]