from utils import get_spark

def compute_stats(table_name="workspace.default.sales"):
    spark = get_spark()

    try:
        df = spark.sql(f"SELECT * FROM {table_name}")
        return {"rows": df.count(), "cols": len(df.columns)}
    except Exception as e:
        return {"error": str(e)}