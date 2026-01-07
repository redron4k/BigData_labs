from pyspark.sql import SparkSession
from pyspark.sql.functions import col, split, explode, count, avg, desc, asc, row_number
from pyspark.sql.window import Window

TRUNCATE = True
TRAGET_GENRES = ["Thriller", "Sci-Fi", "Adventure"]
n_lines = len(TRAGET_GENRES) * 10


def read_csv(filename, small=True):
    base_path = "file:////home/redron/Документы/СиУБД/lab4/ml-latest/"
    base_path_small = "file:////home/redron/Документы/СиУБД/lab4/ml-latest-small/"
    if not small:
        return spark.read.csv(base_path + filename, header=True, inferSchema=True)
    else:
        return spark.read.csv(base_path_small + filename, header=True, inferSchema=True)


spark = SparkSession.builder \
    .appName("lab4") \
    .getOrCreate()

movies_df = read_csv("movies.csv", small=False)
ratings_df = read_csv("ratings.csv", small=False)

movies_with_genres = movies_df.withColumn("genre", explode(split(col("genres"), "\\|")))

filtered_movies = movies_with_genres.filter(col("genre").isin(TRAGET_GENRES))
genre_counts = filtered_movies.groupBy("genre").agg(count("movieId").alias("n_films"))

print("1. Фильмы по жанрам")
genre_counts.show()

movie_ratings_count = ratings_df.groupBy("movieId").agg(
    count("rating").alias("n_rating"),
    avg("rating").alias("avg_rating")
)

movies_with_ratings = filtered_movies.join(movie_ratings_count, "movieId", "inner")
movies_with_ratings_filtered = movies_with_ratings.filter(col("n_rating") > 10)

window_n_rating_desc= Window.partitionBy("genre").orderBy(col("n_rating").desc())
top_rated_movies = (
    movies_with_ratings_filtered
    .withColumn("rank", row_number().over(window_n_rating_desc))
    .filter(col("rank") <= 10)
    .drop("rank")
)
print("2. Топ-10 часто оцениваемых фильмов")
top_rated_movies.show(n_lines, truncate=TRUNCATE)

window_n_rating_asc = Window.partitionBy("genre").orderBy(col("n_rating").asc())
least_rated_movies = (
    movies_with_ratings_filtered
    .withColumn("rank", row_number().over(window_n_rating_asc))
    .filter(col("rank") <= 10)
    .drop("rank")
)

print("3. ТОп-10 редко оцениваемых фильмов (>10 отзывов)")
least_rated_movies.show(n_lines, truncate=TRUNCATE)

window_avg_desc = Window.partitionBy("genre").orderBy(col("avg_rating").desc())
highest_avg_rating_movies = (
    movies_with_ratings_filtered
    .withColumn("rank", row_number().over(window_avg_desc))
    .filter(col("rank") <= 10)
    .drop("rank")
)
print("4. Топ-10 лучших фильмов (>10 отзывов)")
highest_avg_rating_movies.show(n_lines, truncate=TRUNCATE)

window_avg_asc = Window.partitionBy("genre").orderBy(col("avg_rating").asc())
lowest_avg_rating_movies = (
    movies_with_ratings_filtered
    .withColumn("rank", row_number().over(window_avg_asc))
    .filter(col("rank") <= 10)
    .drop("rank")
)
print("5. Топ-10 худших фильмов (>10 отзывов)")
lowest_avg_rating_movies.show(n_lines, truncate=TRUNCATE)

spark.stop()
