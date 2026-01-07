from pyspark.sql import SparkSession
from pyspark.ml.recommendation import ALS
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.sql.functions import col, avg, lit
from pyspark.ml.tuning import ParamGridBuilder, CrossValidator
from pprint import pprint

def read_csv(filename, small=True):
    base_path = "file:////home/redron/Документы/СиУБД/lab4/ml-latest/"
    base_path_small = "file:////home/redron/Документы/СиУБД/lab4/ml-latest-small/"
    if not small:
        return spark.read.csv(base_path + filename, header=True, inferSchema=True)
    else:
        return spark.read.csv(base_path_small + filename, header=True, inferSchema=True)


spark = SparkSession.builder \
    .appName("lab4") \
    .config("spark.driver.memory", "8g") \
    .config("spark.executor.memory", "8g") \
    .getOrCreate()

ratings_df = read_csv("ratings.csv", small=False)

train_df, test_df = ratings_df.randomSplit([0.8, 0.2], seed=42)

avg_rating = train_df.select(avg("rating")).collect()[0][0]
print(f"Среднее значение рейтинга в test_df: {avg_rating}")

test_with_avg = test_df.withColumn("prediction", lit(avg_rating))
evaluator = RegressionEvaluator(metricName="rmse", labelCol="rating", predictionCol="prediction")
rmse_avg = evaluator.evaluate(test_with_avg)
print(f"RMSE при предсказании среднего рейтинга: {rmse_avg}")

als = ALS(
    maxIter=15,
    regParam=0.1,
    rank=20,
    userCol="userId",
    itemCol="movieId",
    ratingCol="rating",
    coldStartStrategy="drop",
    implicitPrefs=False,
    alpha=1.0,
)

# param_grid = ParamGridBuilder() \
#     .addGrid(als.maxIter, [i for i in range(5, 21, 3)]) \
#     .addGrid(als.regParam, [0.01, 0.1]) \
#     .build()
# cv = CrossValidator(estimator=als, estimatorParamMaps=param_grid, evaluator=evaluator, numFolds=3)
# cv_model = cv.fit(train_df)
# model = cv_model.bestModel

model = als.fit(train_df)
predictions = model.transform(test_df)


rmse_als = evaluator.evaluate(predictions)
print(f"RMSE для модели ALS по схожести пользователей: {rmse_als}")
# print("Лучшие параметры:")
# pprint(best_model.extractParamMap())

# spark.stop()

"""
Итоговые лучшие параметры (подобраны по grid search на маленькои датасете):
    maxIter=15,
    regParam=0.1,
Результаты:
    RMSE(avg of small) = 1.050437770716982
    RMSE(avg of full) = 1.0638603309813253

    RMSE(small) = 0.8782480255720356
    RMSE(full) = 0.8029429135519021
"""


