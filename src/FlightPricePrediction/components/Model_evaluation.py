from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score


def evaluate(model, train, test):
    actual = test.price
    predicted = model.predict(test.drop(columns="price"))
    return dict(test_rows=len(test), train_rows=len(train),
                median_mae=mean_absolute_error(actual, [train.price.median()] * len(test)),
                mae=mean_absolute_error(actual, predicted),
                rmse=root_mean_squared_error(actual, predicted),
                r2=r2_score(actual, predicted))
