from pyspark.sql import SparkSession
from pyspark.sql.functions import window, col, to_timestamp, from_json
from pyspark.sql.types import StructType, StringType, TimestampType

dto = StructType() \
    .add("username", StringType()) \
    .add("timestamp", StringType())


spark = SparkSession.builder \
    .appName("TelegramAnalytics") \
    .config(
        "spark.jars",
        "/home/redron/Документы/СиУБД/lab3/spark-sql-kafka-0-10_2.12-3.5.7.jar,"
        "/home/redron/Документы/СиУБД/lab3/spark-token-provider-kafka-0-10_2.12-3.5.7.jar,"
        "/home/redron/Документы/СиУБД/lab3/kafka-clients-3.5.0.jar"
    ) \
    .getOrCreate()

df = spark.readStream \
    .format("kafka") \
    .option("kafka.bootstrap.servers", "localhost:9092") \
    .option("subscribe", "telegram_messages") \
    .load() \
    .selectExpr("CAST(value AS STRING) as json_str")

parsedf = df.select(from_json(col("json_str"), dto).alias("data")) \
    .select("data.*") \
    .withColumn("timestamp", to_timestamp(col("timestamp")))

query1 = parsedf.groupBy(window(col("timestamp"), "1 minute", "30 seconds"), col("username")) \
    .count() \
    .orderBy(col("count").desc())

query2 = parsedf.groupBy(window(col("timestamp"), "10 minutes", "30 seconds"), col("username")) \
    .count() \
    .orderBy(col("count").desc())

query_stream1 = query1.writeStream \
    .outputMode("complete") \
    .format("console") \
    .option("truncate", False) \
    .start()

query_stream2 = query2.writeStream \
    .outputMode("complete") \
    .format("console") \
    .option("truncate", False) \
    .start()


try:
    while True:
        pass
except KeyboardInterrupt:
    query_stream1.stop()
    query_stream2.stop()
    print("Потоки остановлены.")
