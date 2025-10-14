#!/bin/bash

echo "AIRFLOW_UID=$(id -u)" > .env

mkdir -p ./dags ./logs ./plugins ./config

cp ./airflow_examples/airflow_basics.py .dags/airflow_basics.py