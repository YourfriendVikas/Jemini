# Jemini
This is make in India. To make best Ai . Welcome 🤗 in this App or web
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

# 1. Dataset: Training sentences and their labels
training_data = [
    ("I love this movie, it was fantastic!", "Positive"),
    ("Great experience, highly recommended!", "Positive"),
    ("Awesome product, I am super happy!", "Positive"),
    ("This is the best thing ever!", "Positive"),
    ("Terrible quality, I am very disappointed.", "Negative"),
    ("Worst service ever, totally useless.", "Negative"),
    ("I hate this product, waste of money.", "Negative"),
    ("Bad experience, never buying again.", "Negative"),
]

# Split into inputs (X) and labels (y)
X_train, y_train = zip(*training_data)

# 2. Build the AI Pipeline
# CountVectorizer converts text words into numerical vectors
# MultinomialNB is a Naive Bayes algorithm suited for text classification
ai_model = make_pipeline(CountVectorizer(), MultinomialNB())

# 3. Train the AI model
ai_model.fit(X_train, y_train)

# 4. Test the AI on new, unseen sentences
test_sentences = [
    "I really love using this software!",
    "This was a terrible waste of time.",
    "The customer support was awesome.",
]

print("--- AI PREDICTIONS ---")
for sentence in test_sentences:
    prediction = ai_model.predict([sentence])[0]
    print(f"Sentence: \"{sentence}\" -> Sentiment: {prediction}")
    
