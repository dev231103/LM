Aim: Develop an API to deploy your model and perform predictions.

from flask import Flask, request, jsonify

app = Flask(__name__)

# Dummy sentiment model
def dummy_model(input_data):
    input_data = input_data.lower()
    if "good" in input_data:
        return "Positive"
    elif "bad" in input_data:
        return "Negative"
    else:
        return "Neutral"

# Home route
@app.route("/", methods=["GET"])
def home():
    return "Use POST /predict with JSON"

# Prediction route
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)

        # Accept list of texts
        if "texts" in data:
            results = []
            for sentence in data["texts"]:
                pred = dummy_model(sentence)
                results.append({
                    "input": sentence,
                    "prediction": pred
                })
            return jsonify(results), 200

        # Accept single text
        if "text" in data:
            input_text = data["text"]
            prediction = dummy_model(input_text)
            return jsonify({
                "input": input_text,
                "prediction": prediction
            }), 200

        return jsonify({
            "error": "JSON must contain 'text' or 'texts'"
        }), 400

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 500

# Run app
if __name__ == "__main__":
    app.run(debug=True)



➢ Create a New Request in Postman app, click New (or +) to open a new request tab.
➢ Set the request type to POST from the dropdown next to the URL bar.
➢ In Enter URL, Enter your Flask API URL: http://127.0.0.1:5000/predict
➢ Below Enter URL, Go to Headers tab,
Add/Select = Key: Content-Type, Value: application/json
➢ Below Enter URL, Go to Body tab,
Select Raw radio-button, besides in drop-down select data-type as JSON
➢ In the textbox enter the below JSON data, (you can modify as per your choice)
{
"texts": [
"The product is good, but not so good",
"Today is a windy day, but sun is on the head",
"The product quality is bad and I am not happy with it "
]
}
➢ Click on the Send Button, to send the request.
➢ Postman will display the server’s response in the lower panel.
