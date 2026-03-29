import pandas as pd 
import numpy as np 
from sklearn.model_selection import train_test_split 
import nltk 
import re 
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


data = pd.read_csv("data/spam.csv", encoding='latin-1')
# print(data.head())

def clean_text(text) : 
    text = text.lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    return text
# clean the text in label message : 
data['Message'] = data['Message'].apply(clean_text)
# convert the label of class to number  ham = 0 , spam = 1 : 
data['Class'] = data['Class'].map({'ham': 0 ,'spam': 1})

vectorizer =  TfidfVectorizer()
X = vectorizer.fit_transform(data['Message'])
Y = data['Class']


X_train ,x_test, Y_train , y_test = train_test_split(X,Y, test_size=0.2)

model = LogisticRegression()
model.fit(X_train, Y_train)

accuracy = model.score(x_test, y_test)
print(f"Model Accuracy: {accuracy:.2f}")

while True : 
    msg =input("Enter a message (type exit to exit) : ")
    if msg.lower() == "exit" : 
        break 
    msg_clean = clean_text(msg)
    msg_vector = vectorizer.transform([msg_clean])
    prediction = model.predict(msg_vector)[0] 
    if prediction == 1:
        print("Spam")
    else:
        print("Not Spam")













