from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import LinearRegression
from utils import get_spark

def run_regression(file_path, label_col):
    spark = get_spark("RegressionJob")
    df = spark.read.option("header", True).csv(file_path, inferSchema=True)

    features = [c for c in df.columns if c != label_col]

    assembler = VectorAssembler(inputCols=features, outputCol="features")
    data = assembler.transform(df).select("features", label_col)

    lr = LinearRegression(featuresCol="features", labelCol=label_col)
    model = lr.fit(data)

    return {
        "rmse": model.summary.rootMeanSquaredError,
        "r2": model.summary.r2
    }
