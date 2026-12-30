import json

import pandas as pd
from flask import Flask, request

RESULTS = "results/bids.csv"

app = Flask("bid")


@app.route("/predict", methods=["POST"])
def suggest():
    data = request.get_json(silent=True) or {}
    if "keyword_id" not in data:
        return {"error": "manca keyword_id"}, 400

    table = pd.read_csv(RESULTS)          # riletto a ogni ping
    row = table[table["keyword_id"].astype(str) == str(data["keyword_id"])]
    if row.empty:
        return {"error": "keyword non trovata"}, 404

    return json.loads(row.iloc[0].to_json())


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=9696)