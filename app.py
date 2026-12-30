from math import isfinite
from flask import Flask, request, render_template
from src.FlightPricePrediction.pipeline.Prediction_pipeline import CustomData, PredictPipeline

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16384
cities = "Delhi Mumbai Bangalore Kolkata Hyderabad Chennai".split()
times = "Evening Early_Morning Morning Afternoon Night Late_Night".split()
choices = dict(airline="SpiceJet AirAsia Vistara GO_FIRST Indigo Air_India".split(),
               source_city=cities, destination_city=cities, departure_time=times,
               arrival_time=times, stops=["zero", "one", "two_or_more"],
               classs=["Economy", "Business"])


@app.route("/", methods=["GET", "POST"])
def predict_datapoint():
    if request.method == "GET":
        return render_template("form.html")
    form = request.form
    try:
        fields = {k: form.get(k) for k in choices}
        if any(fields[k] not in choices[k] for k in choices):
            raise ValueError
        duration = float(form.get("duration", ""))
        days = int(form.get("days_left", ""))
        if not isfinite(duration) or duration <= 0 or days < 0:
            raise ValueError
        if fields["source_city"] == fields["destination_city"]:
            raise ValueError
    except (ValueError, OverflowError):
        return render_template("form.html", error="Check the route, selections, positive duration and nonnegative whole days."), 400
    try:
        row = CustomData(**fields, duration=duration, days_left=days).get_data_as_dataframe()
        fare = float(PredictPipeline().predict(row)[0])
        if not isfinite(fare) or fare < 0:
            raise ValueError
    except Exception:
        app.logger.error("Prediction failed. Check the local artifacts.")
        return render_template("form.html", error="Estimates temporarily unavailable."), 503
    return render_template("result.html", final_result=f"{fare:.2f}")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080)
