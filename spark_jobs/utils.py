from pyspark.sql import SparkSession

def get_spark(app_name="CloudMLService"):
    return SparkSession.builder.appName(app_name).getOrCreate()
