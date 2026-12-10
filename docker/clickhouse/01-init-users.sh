#!/bin/sh
set -eu

clickhouse-client --user "$CLICKHOUSE_USER" --password "$CLICKHOUSE_PASSWORD" --multiquery <<-EOSQL
    CREATE DATABASE IF NOT EXISTS adquant;
    CREATE USER IF NOT EXISTS adquant_ch_ingest IDENTIFIED WITH sha256_password BY 'adquant_ch_ingest';
    CREATE USER IF NOT EXISTS adquant_ch_analytics_ro IDENTIFIED WITH sha256_password BY 'adquant_ch_analytics_ro';
    GRANT SELECT, INSERT, ALTER DELETE ON adquant.* TO adquant_ch_ingest;
    GRANT SELECT ON adquant.* TO adquant_ch_analytics_ro;
EOSQL
