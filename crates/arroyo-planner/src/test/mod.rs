mod plan_tests;

use arrow_schema::DataType;
use arroyo_connectors::{
    EmptyConfig,
    nexmark::{NexmarkConnector, NexmarkTable},
};
use arroyo_datastream::logical::LogicalEdgeType;
use arroyo_operator::connector::Connector;
use arroyo_udf_host::parse::NullableType;
use test_log::test;

use crate::{ArroyoSchemaProvider, SqlConfig, parse_and_get_program};

fn get_test_schema_provider() -> ArroyoSchemaProvider {
    let mut schema_provider = ArroyoSchemaProvider::new();

    let nexmark = (NexmarkConnector {})
        .from_config(
            Some(1),
            "nexmark",
            EmptyConfig {},
            NexmarkTable {
                event_rate: 10.0,
                runtime: Some(10.0 * 1_000_000.0),
            },
            None,
        )
        .unwrap();

    schema_provider.add_connector_table(nexmark);

    schema_provider
}

#[test(tokio::test)]
async fn test_udf() {
    let mut schema_provider = get_test_schema_provider();

    schema_provider
        .add_rust_udf("#[udf] fn my_sqr(x: i64) -> i64 { x * x }", "")
        .unwrap();

    schema_provider
        .add_rust_udf(
            "#[udf] fn my_sqr_opt(x: i64) -> Option<i64> { Some(x * x) }",
            "",
        )
        .unwrap();

    let def = schema_provider.udf_defs.get("my_sqr").unwrap();
    assert_eq!(def.ret, NullableType::not_null(DataType::Int64));

    let def = schema_provider.udf_defs.get("my_sqr_opt").unwrap();
    assert_eq!(def.ret, NullableType::null(DataType::Int64));

    let sql = "SELECT my_sqr(bid.auction), my_sqr_opt(bid.auction) FROM nexmark";
    parse_and_get_program(sql, schema_provider, SqlConfig::default())
        .await
        .unwrap();
}

/// Returns the names of the fields each shuffle edge in the planned program routes on
async fn shuffle_routing_keys(sql: &str) -> Vec<Vec<String>> {
    let program = parse_and_get_program(sql, get_test_schema_provider(), SqlConfig::default())
        .await
        .unwrap()
        .program;

    program
        .graph
        .edge_weights()
        .filter(|e| e.edge_type == LogicalEdgeType::Shuffle)
        .map(|e| {
            let fields = e.schema.schema.fields();
            e.schema
                .routing_keys()
                .into_iter()
                .flatten()
                .map(|i| fields[*i].name().clone())
                .collect()
        })
        .collect()
}

#[test(tokio::test)]
async fn test_iceberg_partition_shuffle_routes_on_partition_keys() {
    let sql = r#"
    create table impulse with (connector = 'impulse', event_rate = 100);

    create table sink (
        id TEXT,
        ts TIMESTAMP(6) NOT NULL,
        pg BIGINT,
        cluster TEXT
    ) with (
        connector = 'iceberg',
        'catalog.type' = 'rest',
        'catalog.rest.url' = 'http://localhost:8118/catalog',
        type = 'sink',
        table_name = 'events',
        format = 'parquet',
        'shuffle_by_partition.enabled' = true
    ) PARTITIONED BY (day(ts), bucket(pg, 32), identity(cluster));

    insert into sink
    select cast(counter as TEXT) as id, row_time() as ts, counter as pg,
        cast(subtask_index as TEXT) as cluster
    from impulse;
    "#;

    assert_eq!(
        shuffle_routing_keys(sql).await,
        vec![vec!["__key_0", "__key_1", "__key_2"]]
    );
}

#[test(tokio::test)]
async fn test_filesystem_partition_shuffle_routes_on_partition_key() {
    let sql = r#"
    create table impulse with (connector = 'impulse', event_rate = 100);

    create table sink (
        id TEXT,
        cluster TEXT
    ) with (
        connector = 'filesystem',
        path = 's3://my-bucket/events',
        type = 'sink',
        format = 'parquet',
        'partitioning.fields' = [cluster],
        'shuffle_by_partition.enabled' = true
    );

    insert into sink
    select cast(counter as TEXT) as id, cast(subtask_index as TEXT) as cluster
    from impulse;
    "#;

    assert_eq!(shuffle_routing_keys(sql).await, vec![vec!["__key_0"]]);
}

#[test(tokio::test)]
async fn test_redundant_shuffle_eliminated_for_matching_window_partition() {
    let sql = r#"
    CREATE TABLE events (
        region TEXT NOT NULL,
        val BIGINT NOT NULL
    ) WITH (
        connector = 'kafka',
        bootstrap_servers = 'localhost:9092',
        topic = 'events',
        type = 'source',
        format = 'json'
    );

    SELECT * FROM (
        SELECT *, ROW_NUMBER() OVER (
            PARTITION BY window, region
            ORDER BY total DESC
        ) AS rn
        FROM (
            SELECT region, SUM(val) AS total, tumble(INTERVAL '1 minute') AS window
            FROM events
            GROUP BY region, window
        )
    ) WHERE rn <= 5;
    "#;

    // Only the initial aggregate shuffle on `region` should remain; the window function
    // re-shuffle on `region` is eliminated to a Forward edge.
    assert_eq!(shuffle_routing_keys(sql).await.len(), 1);
}

#[test(tokio::test)]
async fn test_redundant_shuffle_eliminated_for_global_window_top_n() {
    let sql = r#"
    CREATE TABLE events (
        val BIGINT NOT NULL
    ) WITH (
        connector = 'kafka',
        bootstrap_servers = 'localhost:9092',
        topic = 'events',
        type = 'source',
        format = 'json'
    );

    SELECT * FROM (
        SELECT *, ROW_NUMBER() OVER (
            PARTITION BY window
            ORDER BY cnt DESC
        ) AS rn
        FROM (
            SELECT COUNT(*) AS cnt, tumble(INTERVAL '1 minute') AS window
            FROM events
            GROUP BY window
        )
    ) WHERE rn <= 5;
    "#;

    // Both operators have empty routing keys (globally co-located), so only 1 shuffle is needed.
    assert_eq!(shuffle_routing_keys(sql).await.len(), 1);
}

#[test(tokio::test)]
async fn test_non_redundant_shuffle_preserved_when_partition_narrowed() {
    let sql = r#"
    CREATE TABLE events (
        region TEXT NOT NULL,
        tag TEXT NOT NULL
    ) WITH (
        connector = 'kafka',
        bootstrap_servers = 'localhost:9092',
        topic = 'events',
        type = 'source',
        format = 'json'
    );

    SELECT * FROM (
        SELECT *, ROW_NUMBER() OVER (
            PARTITION BY window, region
            ORDER BY cnt DESC
        ) AS rn
        FROM (
            SELECT region, tag, COUNT(*) AS cnt, tumble(INTERVAL '1 minute') AS window
            FROM events
            GROUP BY region, tag, window
        )
    ) WHERE rn <= 5;
    "#;

    // Upstream is partitioned by (region, tag), downstream needs (region): MUST still shuffle.
    assert_eq!(shuffle_routing_keys(sql).await.len(), 2);
}

#[test(tokio::test)]
async fn test_common_subplan_cse_merges_shared_window_aggregate_across_sinks() {
    let sql = r#"
    CREATE TABLE events (
        k BIGINT NOT NULL,
        v BIGINT NOT NULL
    ) WITH (
        connector = 'kafka',
        bootstrap_servers = 'localhost:9092',
        topic = 'events',
        type = 'source',
        format = 'json'
    );

    CREATE TABLE sink_a (
        k BIGINT NOT NULL,
        cnt BIGINT NOT NULL
    ) WITH (
        connector = 'kafka',
        bootstrap_servers = 'localhost:9092',
        topic = 'sink_a',
        type = 'sink',
        format = 'json'
    );

    CREATE TABLE sink_b (
        k BIGINT NOT NULL,
        cnt BIGINT NOT NULL
    ) WITH (
        connector = 'kafka',
        bootstrap_servers = 'localhost:9092',
        topic = 'sink_b',
        type = 'sink',
        format = 'json'
    );

    INSERT INTO sink_a
    SELECT k, COUNT(*) AS cnt FROM events GROUP BY k, tumble(INTERVAL '1 minute');

    INSERT INTO sink_b
    SELECT k, COUNT(*) AS cnt FROM events GROUP BY k, tumble(INTERVAL '1 minute');
    "#;

    let compiled = parse_and_get_program(sql, ArroyoSchemaProvider::new(), SqlConfig::default())
        .await
        .unwrap();

    let agg_count = compiled
        .program
        .graph
        .node_weights()
        .flat_map(|n| n.operator_chain.iter())
        .filter(|(op, _)| {
            op.operator_name == arroyo_datastream::logical::OperatorName::TumblingWindowAggregate
        })
        .count();

    assert_eq!(
        agg_count, 1,
        "expected identical windowed aggregates feeding two sinks to be merged into 1"
    );
}

#[test(tokio::test)]
async fn test_two_phase_local_global_for_global_tumbling_window() {
    let sql = r#"
    CREATE TABLE events (
        v BIGINT NOT NULL
    ) WITH (
        connector = 'kafka',
        bootstrap_servers = 'localhost:9092',
        topic = 'events',
        type = 'source',
        format = 'json'
    );

    SELECT COUNT(*) AS cnt, SUM(v) AS total, tumble(INTERVAL '1 minute') AS w
    FROM events
    GROUP BY w;
    "#;

    let compiled = parse_and_get_program(sql, ArroyoSchemaProvider::new(), SqlConfig::default())
        .await
        .unwrap();

    let tumble_ops = compiled
        .program
        .graph
        .node_weights()
        .flat_map(|n| n.operator_chain.iter())
        .filter(|(op, _)| {
            op.operator_name == arroyo_datastream::logical::OperatorName::TumblingWindowAggregate
        })
        .count();

    assert_eq!(
        tumble_ops, 2,
        "expected local pre-shuffle TumblingWindowAggregate + global InstantWindow rollup"
    );
    assert_eq!(
        shuffle_routing_keys(sql).await.len(),
        1,
        "expected only 1 Shuffle edge (between local and global stages)"
    );
}

#[test(tokio::test)]
async fn test_window_tvf_fusion_merges_different_aggregates_across_sinks() {
    let sql = r#"
    CREATE TABLE events (
        k BIGINT NOT NULL,
        v1 BIGINT NOT NULL,
        v2 BIGINT NOT NULL
    ) WITH (
        connector = 'kafka',
        bootstrap_servers = 'localhost:9092',
        topic = 'events',
        type = 'source',
        format = 'json'
    );

    CREATE TABLE sink_sum (
        k BIGINT NOT NULL,
        total BIGINT
    ) WITH (
        connector = 'kafka',
        bootstrap_servers = 'localhost:9092',
        topic = 'sink_sum',
        type = 'sink',
        format = 'json'
    );

    CREATE TABLE sink_max (
        k BIGINT NOT NULL,
        peak BIGINT
    ) WITH (
        connector = 'kafka',
        bootstrap_servers = 'localhost:9092',
        topic = 'sink_max',
        type = 'sink',
        format = 'json'
    );

    INSERT INTO sink_sum
    SELECT k, SUM(v1) AS total FROM events GROUP BY k, tumble(INTERVAL '1 minute');

    INSERT INTO sink_max
    SELECT k, MAX(v2) AS peak FROM events GROUP BY k, tumble(INTERVAL '1 minute');
    "#;

    let compiled = parse_and_get_program(sql, ArroyoSchemaProvider::new(), SqlConfig::default())
        .await
        .unwrap();

    let agg_count = compiled
        .program
        .graph
        .node_weights()
        .flat_map(|n| n.operator_chain.iter())
        .filter(|(op, _)| {
            op.operator_name == arroyo_datastream::logical::OperatorName::TumblingWindowAggregate
        })
        .count();

    assert_eq!(
        agg_count, 1,
        "expected SUM(v1) and MAX(v2) over same (events, k, tumble(1m)) to fuse into 1 TumblingWindowAggregate"
    );
}

#[test(tokio::test)]
async fn test_debezium_updating_table_prunes_unused_columns() {
    let sql = r#"
    CREATE TABLE cdc_orders (
        id BIGINT NOT NULL PRIMARY KEY,
        amount BIGINT NOT NULL,
        unused_blob TEXT
    ) WITH (
        connector = 'kafka',
        bootstrap_servers = 'localhost:9092',
        topic = 'cdc_orders',
        type = 'source',
        format = 'debezium_json'
    );

    SELECT id, SUM(amount) AS total
    FROM cdc_orders
    GROUP BY id;
    "#;

    let compiled = parse_and_get_program(sql, ArroyoSchemaProvider::new(), SqlConfig::default())
        .await
        .unwrap();

    let shuffle_has_unused = compiled
        .program
        .graph
        .edge_weights()
        .filter(|e| e.edge_type == LogicalEdgeType::Shuffle)
        .any(|e| {
            e.schema
                .schema
                .fields()
                .iter()
                .any(|f| f.name() == "unused_blob")
        });
    assert!(
        !shuffle_has_unused,
        "expected unused_blob pruned from Debezium updating source before UpdatingAggregate shuffle"
    );
}

#[test(tokio::test)]
async fn test_redundant_shuffle_eliminated_after_join_on_same_key() {
    let sql = r#"
    CREATE TABLE a (
        k BIGINT NOT NULL,
        v1 BIGINT NOT NULL
    ) WITH (
        connector = 'kafka',
        bootstrap_servers = 'localhost:9092',
        topic = 'a',
        type = 'source',
        format = 'json'
    );

    CREATE TABLE b (
        k BIGINT NOT NULL,
        v2 BIGINT NOT NULL
    ) WITH (
        connector = 'kafka',
        bootstrap_servers = 'localhost:9092',
        topic = 'b',
        type = 'source',
        format = 'json'
    );

    SELECT a.k, SUM(a.v1 + b.v2) AS total
    FROM a JOIN b ON a.k = b.k
    GROUP BY a.k, tumble(INTERVAL '1 minute');
    "#;

    // Join already hash-partitions on `k`, so the downstream tumble aggregate on `k`
    // does not need a Shuffle edge!
    assert_eq!(shuffle_routing_keys(sql).await.len(), 0);
}

#[test(tokio::test)]
async fn test_redundant_shuffle_eliminated_for_partitioned_sink_matching_group_key() {
    let sql = r#"
    CREATE TABLE events (
        cluster TEXT NOT NULL,
        v BIGINT NOT NULL
    ) WITH (
        connector = 'kafka',
        bootstrap_servers = 'localhost:9092',
        topic = 'events',
        type = 'source',
        format = 'json'
    );

    CREATE TABLE sink (
        cluster TEXT NOT NULL,
        total BIGINT
    ) WITH (
        connector = 'filesystem',
        path = 's3://my-bucket/events',
        type = 'sink',
        format = 'parquet',
        'partitioning.fields' = [cluster],
        'shuffle_by_partition.enabled' = true
    );

    INSERT INTO sink
    SELECT cluster, SUM(v) AS total
    FROM events
    GROUP BY cluster, tumble(INTERVAL '1 minute');
    "#;

    // Only the aggregate shuffle on `cluster` is needed; the sink's partition shuffle
    // on `cluster` is eliminated to Forward.
    assert_eq!(shuffle_routing_keys(sql).await.len(), 1);
}
