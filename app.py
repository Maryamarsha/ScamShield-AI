from flask import Flask, request, jsonify
from scamshield_web import HTML, analyze_sms, analyze_job

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 250000


@app.route("/")
def home():
    return HTML.replace(
        "Processed locally on your computer.",
        "Text is sent to the server for analysis. "
        "Remove personal information before scanning."
    )


@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify({"error": "Invalid input."}), 400

    mode = data.get("mode")
    description = data.get("description", "")

    if not isinstance(description, str) or not description.strip():
        return jsonify({"error": "Please enter text."}), 400

    if len(description) > 20000:
        return jsonify({"error": "Text is too long."}), 400

    try:
        if mode == "sms":
            result = analyze_sms(description.strip())

        elif mode == "job":
            result = analyze_job(data)

        else:
            return jsonify({"error": "Invalid scanner."}), 400

        return jsonify(result)

    except Exception:
        return jsonify({
            "error": "Unable to complete the analysis."
        }), 500


@app.route("/health")
def health():
    return jsonify({"status": "running"})


if __name__ == "__main__":
    app.run(debug=False)
