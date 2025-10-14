from airflow import DAG
from airflow.utils.dates import days_ago
from airflow.operators.python import PythonOperator
from airflow.operators.empty import EmptyOperator
from airflow.providers.amazon.aws.hooks.s3 import S3Hook
from airflow.models import Variable

from datetime import datetime
import time
import io
import logging
import pickle
import pandas as pd
import json

from sklearn.model_selection import train_test_split
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, 
                            recall_score, f1_score)


# Keys
AWS_CONN_ID = "S3_CONNECTION".strip()
S3_BUCKET = Variable.get("S3_BUCKET").strip()
MY_NAME = "Admin"
MY_SURNAME = "Admin"

S3_KEY_MODEL_METRICS = f"{MY_SURNAME}/model_metrics.json"
S3_KEY_PIPELINE_METRICS = f"{MY_SURNAME}/pipeline_metrics.json"


# S3 Through IO
def s3_read_csv(hook: S3Hook, bucket: str, key: str) -> pd.DataFrame:
    buf = io.BytesIO()
    hook.get_conn().download_fileobj(bucket, key, buf)
    buf.seek(0)
    return pd.read_csv(buf)


def s3_upload_csv(hook: S3Hook, df: pd.DataFrame,
                  bucket:str, key: str) -> None:
    buf = io.BytesIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    hook.get_conn().upload_fileobj(buf, bucket, key)


# Tasks


def init_pipe():
    start_dag = datetime.now().isoformat()
    logging.info(f"DAG starts at {start_dag}")
    return start_dag


def data_collect():
    
    df = load_wine(as_frame=True)
    df = df.frame

    try:
        s3_hook = S3Hook(aws_conn_id=AWS_CONN_ID)
        s3_upload_csv(s3_hook, df, S3_BUCKET, f"{MY_SURNAME}/raw_data.csv")
        logging.info("Uploaded raw data")
    except Exception as e:
        logging.error(e)

    return df.to_json()


def split_preproc(**kwargs):

    ti = kwargs["ti"]
    json_data = ti.xcom_pull(task_ids="data_collect")
    df = pd.read_json(json_data)

    X = df.drop("target", axis=1)
    y = df["target"]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=42)

    scaler = StandardScaler()

    try:
        X_train_sd = scaler.fit_transform(X_train)
        X_test_sd = scaler.transform(X_test)
        logging.info("Preprocess done")
    except Exception as e:
        logging.error(f"Failed with {e}")

    X_train_sd = pd.DataFrame(X_train_sd, columns=X_train.columns)
    X_test_sd = pd.DataFrame(X_test_sd, columns=X_test.columns)
    y_train = pd.DataFrame(y_train, columns=['target'])
    y_test = pd.DataFrame(y_test, columns=['target'])

    try:
        s3_hook = S3Hook(aws_conn_id=AWS_CONN_ID)
        s3_upload_csv(s3_hook, X_train_sd, S3_BUCKET, f"{MY_SURNAME}/X_train_sd.csv")
        s3_upload_csv(s3_hook, X_test_sd, S3_BUCKET, f"{MY_SURNAME}/X_test_sd.csv")
        s3_upload_csv(s3_hook, y_train, S3_BUCKET, f"{MY_SURNAME}/y_train.csv")
        s3_upload_csv(s3_hook, y_test, S3_BUCKET, f"{MY_SURNAME}/y_test.csv")
        logging.info("Uploaded splited data")
    except Exception as e:
        logging.error(e)


def train_model():

    s3_hook = S3Hook(aws_conn_id=AWS_CONN_ID)
    X_train_sd = s3_read_csv(s3_hook, S3_BUCKET, f"{MY_SURNAME}/X_train_sd.csv")
    y_train = s3_read_csv(s3_hook, S3_BUCKET, f"{MY_SURNAME}/y_train.csv")
    
    start = time.time()

    lr = LogisticRegression(random_state=42)
    lr_fitted = lr.fit(X_train_sd, y_train)

    end = time.time()
    execu = end - start

    logging.info(f"Model Trained in {execu} sec")

    buf = io.BytesIO()
    pickle.dump(lr_fitted, buf)
    buf.seek(0)
    s3_hook.get_conn().upload_fileobj(buf, S3_BUCKET, f"{MY_SURNAME}/lr.pkl")

    return execu


def metrics_collect(**kwargs):

    ti = kwargs["ti"]
    execu = ti.xcom_pull("train")

    s3_hook = S3Hook(aws_conn_id=AWS_CONN_ID)

    buf = io.BytesIO()
    s3_hook.get_conn().download_fileobj(Bucket=S3_BUCKET, 
                                        Key=f"{MY_SURNAME}/lr.pkl", 
                                        Fileobj=buf)
    buf.seek(0)
    model = pickle.load(buf)
        
    X_test = s3_read_csv(s3_hook, S3_BUCKET, f"{MY_SURNAME}/X_test_sd.csv")
    y_test = s3_read_csv(s3_hook, S3_BUCKET, f"{MY_SURNAME}/y_test.csv")

    pred = model.predict(X_test)

    mets = {"acc": accuracy_score(y_test, pred),
            "f1": f1_score(y_test, pred, average="weighted")}

    metr_buf = io.BytesIO()
    metr_buf.write(json.dumps(mets).encode("utf-8"))
    metr_buf.seek(0)

    s3_hook.get_conn().upload_fileobj(metr_buf, S3_BUCKET, f"{MY_SURNAME}/model_metrics.json")

    return execu

def pipe_metrics(**kwargs):
    ti = kwargs["ti"]
    pipe_load = ti.xcom_pull("metrics_collect")

    s3_hook = S3Hook(aws_conn_id=AWS_CONN_ID)
    pipe_met = {
        "lr_duration": pipe_load
    }

    buf = io.BytesIO()
    buf.write(json.dumps(pipe_met).encode("utf-8"))
    buf.seek(0)

    s3_hook.get_conn().upload_fileobj(buf, S3_BUCKET, f"{MY_SURNAME}/pipeline_metrics.json")
    
    logging.info("Pipe Finished")
    

def clean():
    pass


#DAG

default_args = {"owner": f"{MY_NAME} {MY_SURNAME}", "retries": 1}

with DAG(
    dag_id="hw1",
    default_args=default_args,
    start_date = datetime(2025, 9, 27),
    catchup=False,
    schedule_interval="*/1 * * * *",
    tags=["mlops"]
) as dag:

    
    t1 = PythonOperator(task_id="init", python_callable=init_pipe)
    t2 = PythonOperator(task_id="data_collect", python_callable=data_collect)
    t3 = PythonOperator(task_id="split_data", python_callable=split_preproc)
    t4 = PythonOperator(task_id="train", python_callable=train_model)
    t5 = PythonOperator(task_id="metrics_collect", python_callable=metrics_collect)
    t6 = PythonOperator(task_id="pipe_metrics", python_callable=pipe_metrics)
    t7 = PythonOperator(task_id="clean_data", python_callable=clean)

    t1 >> t2 >> t3 >> t4 >> t5 >> t6 >> t7