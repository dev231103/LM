from flask import Flask, request, jsonify, render_template

app = Flask(__name__)



def dummy_model(input_data):

    input_data = input_data.lower()
    if "good" in input_data:
        return "Positive"
    elif "bad" in input_data:
        return "Negative"
    else:
        return "Neutral"


@app.route("/predict", methods=["POST"])
def predict():
    try:

        data = request.get_json(silent=True)  # silent=True avoids errors if not JSON

        if data and "text" in data:
            input_text = data["text"]
        else:
            # Fallback to form data (from HTML form submission)
            input_text = request.form.get("text", None)
            if not input_text:
                return jsonify({"error": "Missing 'text' field in input"}), 400

        # Perform prediction using the dummy model
        prediction = dummy_model(input_text)

        # Return prediction as JSON
        response = {"input": input_text, "prediction": prediction}
        return jsonify(response), 200

    except Exception as e:
        # Handle unexpected errors gracefully
        return jsonify({"error": str(e)}), 500



@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")
if __name__ == "__main__":
    app.run(debug=True)
