from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import LogisticRegression
from utils import get_spark

def run_classification(file_path, label_col):
    spark = get_spark("ClassificationJob")
    df = spark.read.option("header", True).csv(file_path, inferSchema=True)

    features = [c for c in df.columns if c != label_col]
    assembler = VectorAssembler(inputCols=features, outputCol="features")
    data = assembler.transform(df).select("features", label_col)

    lr = LogisticRegression(featuresCol="features", labelCol=label_col)
    model = lr.fit(data)

    return {"accuracy": model.summary.accuracy}
