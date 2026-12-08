#!/bin/sh
set -eu

psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" <<-EOSQL
    DO \$\$
    BEGIN
        IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'adquant_app') THEN
            CREATE ROLE adquant_app WITH LOGIN PASSWORD 'adquant_app';
        END IF;
    END
    \$\$;
    GRANT CONNECT ON DATABASE adquant TO adquant_app;
    GRANT USAGE ON SCHEMA public TO adquant_app;
EOSQL
