#!/bin/bash

echo "AIRFLOW_UID=$(id -u)" > .env

mkdir -p ./dags ./logs ./plugins ./config

