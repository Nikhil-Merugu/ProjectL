from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from uuid import uuid4

import psycopg
import pytest

from adquant.config import get_settings
from adquant.db.clickhouse import ClickHouseRepository
from adquant.db.migrate import apply_all_migrations
from adquant.db.models import (
    BidDecisionRow,
    CampaignRecord,
    EntityUniverseRow,
    HourlyTelemetryRow,
    OperationalSnapshotRow,
    PolicyConfig,
    ReplayReportRow,
    SkuRecord,
    SnapshotRecord,
    canonical_json_digest,
    compute_decision_checksum,
)
from adquant.db.postgres import PostgresRepository
from adquant.errors import AdquantError, ErrorCode

pytestmark = pytest.mark.skipif(
    os.getenv("ADQUANT_RUN_INTEGRATION_TESTS") != "1",
    reason="Set ADQUANT_RUN_INTEGRATION_TESTS=1 with running Docker services to execute DB tests",
)


@pytest.mark.asyncio
async def test_phase2_real_database_constraints_and_roundtrip() -> None:
    settings = get_settings()
    pg_res, ch_res = apply_all_migrations(settings)
    assert "001_init.sql" in (pg_res.applied + pg_res.skipped)
    assert "001_init.sql" in (ch_res.applied + ch_res.skipped)

    # Re-running migrations must be idempotent
    pg_res2, ch_res2 = apply_all_migrations(settings)
    assert pg_res2.applied == []
    assert ch_res2.applied == []

    pg = PostgresRepository(settings)
    ch = ClickHouseRepository(settings)
    await pg.open()
    ch.open()

    try:
        assert await pg.ping_and_check_migrations() is True
        assert await ch.ping_and_check_migrations() is True

        # 1. Pre-seeded policies v1 & v2 exist and cannot be mutated
        v1 = await pg.get_policy("v1")
        v2 = await pg.get_policy("v2")
        assert v1.config.prior_strength == 20
        assert v1.config.target_profit_factor == 0.8
        assert v2.config.prior_strength == 40
        assert v2.config.target_profit_factor == 0.7

        with pytest.raises(AdquantError) as mut_exc:
            await pg.register_policy(
                policy_id=uuid4(),
                version="v1",
                name="Tampered",
                config=PolicyConfig(prior_strength=99),
            )
        assert mut_exc.value.code == ErrorCode.EXECUTION_CONFLICT

        # 2. PostgreSQL rejects negative/zero price at DB constraint level
        async with await psycopg.AsyncConnection.connect(
            settings.pg_dsn.get_secret_value()
        ) as raw_conn:
            with pytest.raises(psycopg.errors.CheckViolation):
                await raw_conn.execute(
                    """
                    INSERT INTO skus (
                        sku_id, price_cents, cogs_cents, fulfillment_fee_cents,
                        inventory_units, avg_daily_sales
                    ) VALUES ('SKU-NEG', -100, 10, 5, 10, 1.0)
                    """
                )

        # 3. Round-trip SKUs, campaigns, snapshots, and run_registry locks
        sku_id = f"SKU-TEST-{uuid4().hex[:8]}"
        campaign_id = uuid4()
        snapshot_id = uuid4()

        await pg.upsert_skus(
            [
                SkuRecord(
                    sku_id=sku_id,
                    price_cents=2500,
                    cogs_cents=1000,
                    fulfillment_fee_cents=500,
                    inventory_units=50,
                    avg_daily_sales=Decimal("5.0"),
                )
            ]
        )
        sku_map = await pg.get_skus_by_ids([sku_id])
        assert sku_map[sku_id].unit_contribution_cents == 1000
        assert sku_map[sku_id].margin_fraction == Decimal("0.40000000")

        await pg.upsert_campaigns(
            [
                CampaignRecord(
                    campaign_id=campaign_id,
                    sku_id=sku_id,
                    channel="amazon_sp",
                    daily_budget_cents=10_000,
                    status="active",
                )
            ]
        )

        warmup_start = datetime(2026, 5, 2, 0, 0, tzinfo=UTC)
        eval_start = datetime(2026, 6, 1, 0, 0, tzinfo=UTC)
        eval_end = eval_start + timedelta(days=7)
        await pg.create_snapshot(
            SnapshotRecord(
                snapshot_id=snapshot_id,
                profile="tiny",
                root_seed=42,
                warmup_start_ts=warmup_start,
                eval_start_ts=eval_start,
                eval_end_ts=eval_end,
                attribution_cutoff_ts=eval_end,
                status="loading",
            )
        )

        # 4. ClickHouse round-trip with quotes & Unicode literal search term
        literal_term = 'running shoes "pro" — café 100%'
        entity_rows = [
            EntityUniverseRow(
                snapshot_id=snapshot_id,
                campaign_id=campaign_id,
                search_term=literal_term,
                sku_id=sku_id,
                cluster_id="footwear",
                is_thin_data=False,
                initial_bid_cents=85.0,
            )
        ]
        eu_ver = await ch.insert_entity_universe(snapshot_id, entity_rows)
        assert eu_ver.verified_rows == 1

        tel_rows = [
            HourlyTelemetryRow(
                snapshot_id=snapshot_id,
                hour_ts=eval_start,
                campaign_id=campaign_id,
                search_term=literal_term,
                sku_id=sku_id,
                cluster_id="footwear",
                impressions=120,
                clicks=12,
                orders=2,
                spend_cents=960,
                revenue_cents=5000,
            )
        ]
        tel_ver = await ch.insert_hourly_telemetry(snapshot_id, tel_rows)
        assert tel_ver.verified_rows == 1

        op_rows = [
            OperationalSnapshotRow(
                snapshot_id=snapshot_id,
                sku_id=sku_id,
                campaign_id=campaign_id,
                effective_hour_ts=eval_start,
                price_cents=2500,
                cogs_cents=1000,
                fulfillment_fee_cents=500,
                margin_fraction=0.4,
                inventory_units=50,
                avg_daily_sales=5.0,
                daily_budget_cents=10_000,
                campaign_status="active",
            )
        ]
        op_ver = await ch.insert_operational_snapshots(snapshot_id, op_rows)
        assert op_ver.verified_rows == 1

        sealed = await pg.seal_snapshot(
            snapshot_id=snapshot_id,
            entity_count=1,
            telemetry_row_count=1,
            checksum=tel_ver.checksum,
            manifest_json={"profile": "tiny"},
        )
        assert sealed.status == "sealed"

        # 5. Idempotency + active-job lock tests
        run_id = uuid4()
        idem_key = f"idem-{uuid4().hex}"
        payload_hash = canonical_json_digest({"snapshot_id": str(snapshot_id), "policy": "v1"})
        run_rec, is_hit = await pg.acquire_run_lock(
            run_id=run_id,
            run_type="bidding",
            snapshot_id=snapshot_id,
            start_ts=eval_start,
            end_ts=eval_start + timedelta(hours=1),
            random_seed=42,
            request_payload_hash=payload_hash,
            policy_version="v1",
            idempotency_key=idem_key,
            expected_row_count=1,
        )
        assert not is_hit
        assert run_rec.status == "running"

        # Concurrent second job must conflict
        with pytest.raises(AdquantError) as lock_exc:
            await pg.acquire_run_lock(
                run_id=uuid4(),
                run_type="bidding",
                snapshot_id=snapshot_id,
                start_ts=eval_start,
                end_ts=eval_start + timedelta(hours=1),
                random_seed=42,
                request_payload_hash=payload_hash,
                policy_version="v1",
                idempotency_key=f"other-{uuid4().hex}",
            )
        assert lock_exc.value.code == ErrorCode.EXECUTION_CONFLICT

        decision = BidDecisionRow(
            run_id=run_id,
            snapshot_id=snapshot_id,
            policy_version="v1",
            decision_hour=eval_start,
            campaign_id=campaign_id,
            sku_id=sku_id,
            search_term=literal_term,
            cluster_id="footwear",
            is_dry_run=False,
            is_actionable=True,
            trailing_clicks=12,
            trailing_orders=2,
            cluster_cvr=0.1,
            prior_source="cluster",
            prior_alpha0=2.0,
            prior_beta0=18.0,
            posterior_alpha=4.0,
            posterior_beta=28.0,
            selected_cvr=0.125,
            pricing_mode="posterior_mean",
            aov_cents=2500.0,
            aov_source="trailing_observations",
            margin_fraction=0.4,
            target_profit_factor=0.8,
            expected_contribution_per_click_cents=125.0,
            previous_bid_cents=85.0,
            raw_bid_cents=100.0,
            inventory_before_cents=100.0,
            inventory_after_cents=100.0,
            budget_before_cents=100.0,
            budget_after_cents=100.0,
            delta_before_cents=100.0,
            delta_after_cents=100.0,
            bounds_before_cents=100.0,
            bounds_after_cents=100.0,
            pre_round_bid_cents=100.0,
            final_bid_cents=100,
            triggered_reasons=["OPTIMAL_REPRICE"],
            primary_reason="OPTIMAL_REPRICE",
        )
        dec_ver = await ch.insert_bid_decisions(run_id, [decision])
        assert dec_ver.verified_rows == 1
        assert dec_ver.checksum == compute_decision_checksum([decision])

        completed = await pg.complete_run(
            run_id=run_id,
            expected_row_count=1,
            actual_row_count=dec_ver.verified_rows,
            output_checksum=dec_ver.checksum,
        )
        assert completed.status == "completed"

        # Same idempotency key + same body -> idempotent hit
        hit_rec, is_hit2 = await pg.acquire_run_lock(
            run_id=uuid4(),
            run_type="bidding",
            snapshot_id=snapshot_id,
            start_ts=eval_start,
            end_ts=eval_start + timedelta(hours=1),
            random_seed=42,
            request_payload_hash=payload_hash,
            policy_version="v1",
            idempotency_key=idem_key,
        )
        assert is_hit2 and hit_rec.run_id == run_id

        # Same idempotency key + different body -> conflict
        with pytest.raises(AdquantError) as idem_exc:
            await pg.acquire_run_lock(
                run_id=uuid4(),
                run_type="bidding",
                snapshot_id=snapshot_id,
                start_ts=eval_start,
                end_ts=eval_start + timedelta(hours=1),
                random_seed=99,
                request_payload_hash=canonical_json_digest({"different": True}),
                policy_version="v1",
                idempotency_key=idem_key,
            )
        assert idem_exc.value.code == ErrorCode.EXECUTION_CONFLICT

        # Verify ClickHouse read-back preserves exact UTC & literal search term
        eu_arrays = await ch.read_entity_universe_arrays(snapshot_id)
        assert eu_arrays.search_terms == [literal_term]

        tel_arrays = await ch.read_hourly_telemetry_arrays(
            snapshot_id, eval_start, eval_end
        )
        assert tel_arrays.hour_ts == [eval_start]
        assert tel_arrays.search_terms == [literal_term]

        dec_read = await ch.read_bid_decisions(run_id)
        assert len(dec_read) == 1
        assert dec_read[0].search_term == literal_term
        assert dec_read[0].decision_hour == eval_start

        rep_id = uuid4()
        rep = ReplayReportRow(
            comparison_run_id=rep_id,
            baseline_run_id=run_id,
            candidate_run_id=run_id,
            snapshot_id=snapshot_id,
            report_version="1.0",
            report_json='{"status":"ok"}',
            report_checksum=canonical_json_digest({"status": "ok"}),
            created_at=datetime.now(UTC),
        )
        await ch.insert_replay_report(rep)
        rep_read = await ch.read_replay_report(rep_id)
        assert rep_read is not None and rep_read.comparison_run_id == rep_id
    finally:
        ch.close()
        await pg.close()
