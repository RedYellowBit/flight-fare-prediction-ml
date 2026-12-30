from sklearn.base import clone
from sklearn.linear_model import LinearRegression, Lasso, ElasticNet, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from .Data_transformation import DataTransformation


def fit_model(train):
    fit, valid = train_test_split(train, test_size=.2, random_state=42)
    candidates = [LinearRegression(), Lasso(), Ridge(), ElasticNet(),
                  DecisionTreeRegressor(random_state=42), RandomForestRegressor(random_state=42)]
    scores = {}
    preprocess = DataTransformation().get_data_transformation()
    for estimator in candidates:
        pipe = make_pipeline(clone(preprocess), estimator)
        pipe.fit(fit.drop(columns="price"), fit.price)
        predicted = pipe.predict(valid.drop(columns="price"))
        scores[type(estimator).__name__] = mean_absolute_error(valid.price, predicted)
    winner = min(scores, key=scores.get)
    best = next(m for m in candidates if type(m).__name__ == winner)
    model = make_pipeline(preprocess, clone(best)).fit(train.drop(columns="price"), train.price)
    return model, winner, scores
