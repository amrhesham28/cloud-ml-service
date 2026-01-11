from pyspark.ml.fpm import FPGrowth
from utils import get_spark

def run_fpgrowth(file_path):
    spark = get_spark("FPGrowthJob")
    df = spark.read.text(file_path)

    transactions = df.selectExpr("split(value, ',') as items")

    fp = FPGrowth(itemsCol="items", minSupport=0.02, minConfidence=0.3)
    model = fp.fit(transactions)

    return model.freqItemsets.limit(10).collect()
