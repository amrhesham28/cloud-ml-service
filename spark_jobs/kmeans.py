from pyspark.ml.clustering import KMeans
from pyspark.ml.feature import VectorAssembler
from utils import get_spark

def run_kmeans(table_name="workspace.default.sales"):
    spark = get_spark()
    df = spark.sql(f"SELECT * FROM {table_name}")
    
    first_col = df.columns[0]
    df_numeric = df.selectExpr(f"cast(`{first_col}` as double) as feature_col").fillna(0)
    
    assembler = VectorAssembler(inputCols=["feature_col"], outputCol="features")
    data = assembler.transform(df_numeric)
    
    kmeans = KMeans().setK(2).setSeed(1)
    model = kmeans.fit(data)
    return "✅ KMeans Completed Successfully"