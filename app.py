import pickle
from flask import Flask, render_template, request
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

try:
    from tensorflow.keras.models import load_model
    from tensorflow.keras.preprocessing import sequence
except Exception:
    load_model = None
    sequence = None

app = Flask(__name__)
analyzer = SentimentIntensityAnalyzer()
model = None
tokenizer = None


class SimpleTokenizer:
    def __init__(self):
        self.word_to_index = {}
        self.index_to_word = {}

    def texts_to_sequences(self, texts):
        sequences = []
        for text in texts:
            sequence = []
            for word in text.lower().split():
                clean_word = word.strip(".,!?;:'\"")
                if not clean_word:
                    continue
                if clean_word not in self.word_to_index:
                    index = len(self.word_to_index) + 1
                    self.word_to_index[clean_word] = index
                    self.index_to_word[index] = clean_word
                sequence.append(self.word_to_index[clean_word])
            sequences.append(sequence)
        return sequences


def load_keras_model():
    global model
    if load_model is None:
        model = None
        return

    try:
        model = load_model("models/uci_sentimentanalysis.h5")
    except Exception:
        model = None


def load_tokenizer():
    global tokenizer
    try:
        with open("models/tokenizer.pickle", "rb") as handle:
            tokenizer = pickle.load(handle)
    except Exception:
        tokenizer = None


@app.before_request
def before_first_request():
    load_keras_model()
    load_tokenizer()


def sentiment_analysis(input_text):
    if tokenizer is None or model is None:
        load_tokenizer()
        load_keras_model()

    if tokenizer is None or model is None or sequence is None:
        return 0.5

    try:
        user_sequences = tokenizer.texts_to_sequences([input_text])
        user_sequences_matrix = sequence.pad_sequences(user_sequences, maxlen=1225)
        prediction = model.predict(user_sequences_matrix)
        return round(float(prediction[0][0]), 2)
    except Exception:
        return 0.5


@app.route("/", methods=["GET", "POST"])
def index():
    sentiment = None
    if request.method == "POST":
        text = request.form.get("user_text", "").strip()
        if text:
            vader_scores = analyzer.polarity_scores(text)
            sentiment = {
                "positive": round(vader_scores["pos"] * 100, 2),
                "negative": round(vader_scores["neg"] * 100, 2),
                "neutral": round(vader_scores["neu"] * 100, 2),
                "compound": round(vader_scores["compound"] * 100, 2),
                "custom model positive": sentiment_analysis(text),
            }
    return render_template("form.html", sentiment=sentiment)


if __name__ == "__main__":
    app.run(debug=True)
