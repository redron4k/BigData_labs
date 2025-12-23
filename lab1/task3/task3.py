from pyspark import SparkContext
import csv
import math

def load_csv(filename="./places.csv"):
	with open(filename, "r") as f:
		rd = csv.reader(f)
		headers = next(rd)
		return [row for row in rd]

def get_cos_sim(pair):
    film1, film2 = pair
    film_id1, rat1 = film1
    film_id2, rat2 = film2
    d_rat1 = dict(rat1)
    d_rat2 = dict(rat2)

    users_intersection = set(d_rat1.keys()) & set(d_rat2.keys())

    dot_product = sum(d_rat1[user] * d_rat2[user] for user in users_intersection)

    norm1 = math.sqrt(sum(rat ** 2 for rat in d_rat1.values()))
    norm2 = math.sqrt(sum(rat ** 2 for rat in d_rat2.values()))

    if norm1 * norm2 == 0:
        return (film_id1, film_id2, 0)
    else:
        return (film_id1, film_id2, dot_product / (norm1 * norm2))

def add_titles(pair):
    id1, id2, sim = pair
    title1 = d_movies.get(id1, "Unknown")
    title2 = d_movies.get(id2, "Unknown")
    return (id1, title1, id2, title2, sim)


sc = SparkContext("local[*]", "lab1_task3")

ratings_data = load_csv("./ml-latest-small/ratings.csv")
ratings_rdd = sc.parallelize(ratings_data).map(lambda x: (int(x[0]), int(x[1]), float(x[2])))

movies_data = load_csv("./ml-latest-small/movies.csv")
movies_rdd = sc.parallelize(movies_data).map(lambda x: (int(x[0]), x[1]))

#	TASK 3.1
print("\nTask 3.1:")

movie_user_ratings = ratings_rdd.map(lambda x: (x[1], (x[0], x[2])))
grouped_ratings = movie_user_ratings.groupByKey()

movie_pairs = grouped_ratings.cartesian(grouped_ratings)

filtered_pairs = movie_pairs.filter(lambda x: x[0][0] < x[1][0])

cos_sims = filtered_pairs.map(get_cos_sim)

for id1, id2, sim in cos_sims.take(10):
    print(f"id{id1} <-> id{id2}\t{sim}")

#	TASK 3.2
print("\nTask 3.2:")

id589_sims = cos_sims.filter(lambda x: x[0] == 589 or x[1] == 589).map(
    lambda x: (x[0], x[1], x[2]) if x[0] == 589 else (x[1], x[0], x[2])
).distinct()

for id1, id2, sim in id589_sims.take(10):
    print(f"id{id1} <-> id{id2}\t{sim}")

#	TASK 3.3
print("\nTask 3.3:")

d_movies = dict(movies_rdd.collect())
title_sims = cos_sims.map(add_titles)

for id1, title1, id2, title2, sim in title_sims.take(10):
    print(f"{title1}(id{id1}) <-> {title2}(id{id2})\t{sim}")


#   TASK 3.4
print("\nTask 3.4:")

top_similar = title_sims.takeOrdered(10, key=lambda x: -x[4])

for id1, title1, id2, title2, sim in top_similar:
    print(f"{title1}(id{id1}) <-> {title2}(id{id2})\t{sim}")

sc.stop()
