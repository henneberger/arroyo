use std::collections::HashMap;
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use arrow::datatypes::IntervalMonthDayNanoType;
use arroyo_datastream::logical::{LogicalEdge, LogicalEdgeType, LogicalGraph, LogicalNode};
use arroyo_rpc::TIMESTAMP_FIELD;
use arroyo_rpc::df::{ArroyoSchema, ArroyoSchemaRef};

use async_trait::async_trait;
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion, TreeNodeVisitor};
use datafusion::common::{
    DFSchema, DFSchemaRef, DataFusionError, Result, ScalarValue, Spans, TableReference, plan_err,
};
use datafusion::execution::TaskContext;
use datafusion::execution::context::SessionState;
use datafusion::functions::datetime::date_bin;
use datafusion::logical_expr::{Expr, Extension, LogicalPlan, UserDefinedLogicalNode};
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_planner::{DefaultPhysicalPlanner, ExtensionPlanner, PhysicalPlanner};
use datafusion_proto::protobuf::{PhysicalExprNode, PhysicalPlanNode};
use petgraph::graph::{DiGraph, NodeIndex};
use tokio::runtime::Builder;
use tokio::sync::oneshot;

use crate::extension::aggregate::AggregateExtension;
use crate::extension::debezium::{
    DEBEZIUM_UNROLLING_EXTENSION_NAME, DebeziumUnrollingExtension, TO_DEBEZIUM_EXTENSION_NAME,
};
use crate::extension::join::JoinExtension;
use crate::extension::key_calculation::{KeyCalculationExtension, KeysOrExprs};
use crate::extension::projection::ProjectionExtension;
use crate::extension::updating_aggregate::UpdatingAggregateExtension;
use crate::extension::window_fn::WindowFunctionExtension;
use crate::extension::{ArroyoExtension, NodeWithIncomingEdges};
use crate::physical::{
    ArroyoMemExec, ArroyoPhysicalExtensionCodec, DebeziumUnrollingExec, DecodingContext,
    ToDebeziumExec,
};
use crate::schemas::add_timestamp_field_arrow;
use crate::{ArroyoSchemaProvider, SqlConfig};
use datafusion_proto::physical_plan::DefaultPhysicalExtensionCodec;
use datafusion_proto::physical_plan::to_proto::serialize_physical_expr;
use datafusion_proto::{
    physical_plan::AsExecutionPlan,
    protobuf::{AggregateMode, physical_plan_node::PhysicalPlanType},
};
use prost::Message;

pub(crate) struct PlanToGraphVisitor<'a> {
    graph: DiGraph<LogicalNode, LogicalEdge>,
    output_schemas: HashMap<NodeIndex, ArroyoSchemaRef>,
    named_nodes: HashMap<NamedNode, NodeIndex>,
    /// Partitioning key column names guaranteed on each node's output (`InterestingOrders` trait).
    partition_keys: HashMap<NodeIndex, Vec<String>>,
    /// Source column names extracted as routing keys by each `KeyCalculationExtension` node.
    computed_key_cols: HashMap<NodeIndex, Vec<String>>,
    // each node that needs to know its inputs should push an empty vec in pre_visit.
    // In post_visit each node should clean up its vec and push its index to the last vec, if present.
    traversal: Vec<Vec<NodeIndex>>,
    planner: Planner<'a>,
}

impl<'a> PlanToGraphVisitor<'a> {
    pub fn new(
        schema_provider: &'a ArroyoSchemaProvider,
        session_state: &'a SessionState,
        sql_config: &'a SqlConfig,
    ) -> Self {
        Self {
            graph: Default::default(),
            output_schemas: Default::default(),
            named_nodes: Default::default(),
            partition_keys: Default::default(),
            computed_key_cols: Default::default(),
            traversal: vec![],
            planner: Planner::new(schema_provider, session_state, sql_config),
        }
    }
}

pub(crate) struct Planner<'a> {
    schema_provider: &'a ArroyoSchemaProvider,
    planner: DefaultPhysicalPlanner,
    session_state: &'a SessionState,
    pub(crate) sql_config: &'a SqlConfig,
}

impl<'a> Planner<'a> {
    pub(crate) fn new(
        schema_provider: &'a ArroyoSchemaProvider,
        session_state: &'a SessionState,
        sql_config: &'a SqlConfig,
    ) -> Self {
        let planner = DefaultPhysicalPlanner::with_extension_planners(vec![Arc::new(
            ArroyoExtensionPlanner {},
        )]);
        Self {
            schema_provider,
            planner,
            session_state,
            sql_config,
        }
    }

    pub(crate) fn sync_plan(&self, plan: &LogicalPlan) -> Result<Arc<dyn ExecutionPlan>> {
        let fut = self.planner.create_physical_plan(plan, self.session_state);
        let (tx, mut rx) = oneshot::channel();
        thread::scope(|s| {
            let _handle = tokio::runtime::Handle::current();
            let builder = thread::Builder::new();
            let builder = if cfg!(debug_assertions) {
                // Debug modes can end up with stack overflows because DataFusion is stack heavy.
                builder.stack_size(10_000_000)
            } else {
                builder
            };
            builder
                .spawn_scoped(s, move || {
                    let rt = Builder::new_current_thread().enable_all().build().unwrap();
                    rt.block_on(async {
                        let plan = fut.await;
                        tx.send(plan).unwrap();
                    });
                })
                .unwrap();
        });

        rx.try_recv().unwrap()
    }
    pub(crate) fn create_physical_expr(
        &self,
        expr: &Expr,
        input_dfschema: &DFSchema,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        self.planner
            .create_physical_expr(expr, input_dfschema, self.session_state)
    }

    pub(crate) fn serialize_as_physical_expr(
        &self,
        expr: &Expr,
        schema: &DFSchema,
    ) -> Result<Vec<u8>> {
        let physical = self.create_physical_expr(expr, schema)?;
        let proto = serialize_physical_expr(&physical, &DefaultPhysicalExtensionCodec {})?;
        Ok(proto.encode_to_vec())
    }

    // This splits aggregates into two parts, the partial aggregation and the final aggregation.
    // This needs to be done in physical space as that's the only point at which this split is realized.
    pub(crate) fn split_physical_plan(
        &self,
        key_indices: Vec<usize>,
        aggregate: &LogicalPlan,
        add_timestamp_field: bool,
    ) -> Result<SplitPlanOutput> {
        let physical_plan = self.sync_plan(aggregate)?;
        let codec = ArroyoPhysicalExtensionCodec {
            context: DecodingContext::Planning,
        };
        let mut physical_plan_node =
            PhysicalPlanNode::try_from_physical_plan(physical_plan.clone(), &codec)?;
        let PhysicalPlanType::Aggregate(mut final_aggregate_proto) = physical_plan_node
            .physical_plan_type
            .take()
            .ok_or_else(|| DataFusionError::Plan("missing physical plan type".to_string()))?
        else {
            return plan_err!("unexpected physical plan type");
        };
        let AggregateMode::Final = final_aggregate_proto.mode() else {
            return plan_err!("unexpected physical plan type");
        };
        // pull out the partial aggregation, so we can checkpoint it.
        let partial_aggregation_plan = *final_aggregate_proto
            .input
            .take()
            .ok_or_else(|| DataFusionError::Plan("missing input".to_string()))?;

        // need to convert to ExecutionPlan to get the partial schema.
        // Decoding resolves functions through TaskContext. Retain the
        // same custom UDFs that were used to build the logical plan.
        let task_context = TaskContext::new(
            None,
            self.session_state.session_id().to_string(),
            self.session_state.config().clone(),
            self.schema_provider.functions.clone(),
            HashMap::new(),
            self.schema_provider.aggregate_functions.clone(),
            self.schema_provider.window_functions.clone(),
            self.session_state.runtime_env().clone(),
        );
        let partial_aggregation_exec_plan =
            partial_aggregation_plan.try_into_physical_plan(&task_context, &codec)?;

        let partial_schema = partial_aggregation_exec_plan.schema();
        let final_input_table_provider =
            ArroyoMemExec::new("partial".into(), partial_schema.clone());

        final_aggregate_proto.input = Some(Box::new(PhysicalPlanNode::try_from_physical_plan(
            Arc::new(final_input_table_provider),
            &codec,
        )?));

        let finish_plan = PhysicalPlanNode {
            physical_plan_type: Some(PhysicalPlanType::Aggregate(final_aggregate_proto)),
        };

        let (partial_schema, timestamp_index) = if add_timestamp_field {
            (
                add_timestamp_field_arrow((*partial_schema).clone()),
                partial_schema.fields().len(),
            )
        } else {
            (partial_schema.clone(), partial_schema.fields().len() - 1)
        };

        let partial_schema = ArroyoSchema::new_keyed(partial_schema, timestamp_index, key_indices);

        Ok(SplitPlanOutput {
            partial_aggregation_plan,
            partial_schema,
            finish_plan,
        })
    }

    pub fn binning_function_proto(
        &self,
        width: Duration,
        input_schema: DFSchemaRef,
    ) -> Result<PhysicalExprNode> {
        let date_bin = date_bin().call(vec![
            Expr::Literal(
                ScalarValue::IntervalMonthDayNano(Some(IntervalMonthDayNanoType::make_value(
                    0,
                    0,
                    width.as_nanos() as i64,
                ))),
                None,
            ),
            Expr::Column(datafusion::common::Column {
                relation: None,
                name: TIMESTAMP_FIELD.into(),
                spans: Spans::new(),
            }),
        ]);

        let binning_function = self.create_physical_expr(&date_bin, &input_schema)?;
        serialize_physical_expr(&binning_function, &DefaultPhysicalExtensionCodec {})
    }
}

#[derive(Hash, Eq, PartialEq, Clone, Debug)]
pub(crate) enum NamedNode {
    Source(TableReference),
    Watermark(TableReference),
    RemoteTable(TableReference),
    Sink(TableReference),
}

struct ArroyoExtensionPlanner {}

#[async_trait]
impl ExtensionPlanner for ArroyoExtensionPlanner {
    async fn plan_extension(
        &self,
        _planner: &dyn PhysicalPlanner,
        node: &dyn UserDefinedLogicalNode,
        _logical_inputs: &[&LogicalPlan],
        physical_inputs: &[Arc<dyn ExecutionPlan>],
        _session_state: &SessionState,
    ) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        let schema = node.schema().inner().clone();
        if let Ok::<&dyn ArroyoExtension, _>(arroyo_extension) = node.try_into()
            && arroyo_extension.transparent()
        {
            match node.name() {
                DEBEZIUM_UNROLLING_EXTENSION_NAME => {
                    let node = node
                        .as_any()
                        .downcast_ref::<DebeziumUnrollingExtension>()
                        .unwrap();
                    let input = physical_inputs[0].clone();
                    return Ok(Some(Arc::new(DebeziumUnrollingExec::try_new(
                        input,
                        node.primary_keys.clone(),
                    )?)));
                }
                TO_DEBEZIUM_EXTENSION_NAME => {
                    let input = physical_inputs[0].clone();
                    return Ok(Some(Arc::new(ToDebeziumExec::try_new(input)?)));
                }
                _ => return Ok(None),
            }
        };
        let name =
            if let Some(key_extension) = node.as_any().downcast_ref::<KeyCalculationExtension>() {
                key_extension.name.clone()
            } else {
                None
            };
        Ok(Some(Arc::new(ArroyoMemExec::new(
            name.unwrap_or("memory".to_string()),
            schema,
        ))))
    }
}

impl PlanToGraphVisitor<'_> {
    fn add_index_to_traversal(&mut self, index: NodeIndex) {
        if let Some(last) = self.traversal.last_mut() {
            last.push(index);
        }
    }

    pub(crate) fn add_plan(&mut self, plan: LogicalPlan) -> Result<()> {
        self.traversal.clear();
        plan.visit(self)?;
        Ok(())
    }

    pub fn into_graph(self) -> LogicalGraph {
        self.graph
    }

    pub fn build_extension(
        &mut self,
        input_nodes: Vec<NodeIndex>,
        udln: &dyn UserDefinedLogicalNode,
        extension: &dyn ArroyoExtension,
    ) -> Result<()> {
        if let Some(node_name) = extension.node_name()
            && self.named_nodes.contains_key(&node_name)
        {
            // we should've short circuited
            return plan_err!(
                "extension {:?} has already been planned, shouldn't try again.",
                node_name
            );
        }

        let input_schemas = input_nodes
            .iter()
            .map(|index| {
                Ok(self
                    .output_schemas
                    .get(index)
                    .ok_or_else(|| DataFusionError::Plan("missing input node".to_string()))?
                    .clone())
            })
            .collect::<Result<Vec<_>>>()?;

        let NodeWithIncomingEdges { node, mut edges } =
            extension.plan_node(&self.planner, self.graph.node_count(), input_schemas)?;

        // Redundant shuffle elimination (`CypherLean/Optimize/InterestingOrders.lean`):
        // If a keyed operator's incoming Shuffle edge routes on keys `d` and the upstream
        // stream is already partitioned by `u` where `u ⊆ d` (or both are globally co-located
        // with empty keys), replace the Shuffle edge with Forward.
        let is_keyed_shuffle_op = udln.as_any().is::<AggregateExtension>()
            || udln.as_any().is::<UpdatingAggregateExtension>()
            || udln.as_any().is::<WindowFunctionExtension>()
            || udln.as_any().is::<ProjectionExtension>();
        let mut new_partition_keys: Option<Vec<String>> = None;

        if is_keyed_shuffle_op
            && input_nodes.len() == 1
            && edges.len() == 1
            && edges[0].edge_type == LogicalEdgeType::Shuffle
        {
            let src = input_nodes[0];
            if let Some(down_keys) = self.computed_key_cols.get(&src).cloned() {
                if let Some(up_keys) = self.partition_keys.get(&src) {
                    let redundant = (up_keys.is_empty() && down_keys.is_empty())
                        || (!up_keys.is_empty()
                            && up_keys.iter().all(|k| down_keys.contains(k)));
                    if redundant {
                        edges[0].edge_type = LogicalEdgeType::Forward;
                    }
                }
                new_partition_keys = Some(down_keys);
            }
        } else if udln.as_any().is::<JoinExtension>() && input_nodes.len() == 2 {
            // JoinExtension hash-partitions both inputs on their join keys, so its output
            // is guaranteed to be partitioned by the left (and equivalently right) join keys.
            if let Some(left_keys) = self.computed_key_cols.get(&input_nodes[0]).cloned()
                && !left_keys.is_empty()
            {
                new_partition_keys = Some(left_keys);
            }
        }

        let node_index = self.graph.add_node(node);
        self.add_index_to_traversal(node_index);

        for (source, edge) in input_nodes.iter().copied().zip(edges.iter().cloned()) {
            self.graph.add_edge(source, node_index, edge);
        }

        let output_schema: ArroyoSchemaRef = extension.output_schema().into();

        // Track computed routing key column names for KeyCalculationExtension and propagate
        // partitioning traits through key-preserving Forward edges.
        if let Some(key_ext) = udln.as_any().downcast_ref::<KeyCalculationExtension>() {
            if let Some(key_cols) = extract_key_calc_column_names(key_ext) {
                self.computed_key_cols.insert(node_index, key_cols);
            }
            if input_nodes.len() == 1
                && let Some(up_keys) = self.partition_keys.get(&input_nodes[0]).cloned()
                && schema_contains_all_columns(&output_schema, &up_keys)
            {
                self.partition_keys.insert(node_index, up_keys);
            }
        } else if let Some(keys) = new_partition_keys {
            if schema_contains_all_columns(&output_schema, &keys) {
                self.partition_keys.insert(node_index, keys);
            }
        } else if input_nodes.len() == 1
            && edges.len() == 1
            && edges[0].edge_type == LogicalEdgeType::Forward
            && let Some(up_keys) = self.partition_keys.get(&input_nodes[0]).cloned()
            && schema_contains_all_columns(&output_schema, &up_keys)
        {
            self.partition_keys.insert(node_index, up_keys);
        }

        self.output_schemas.insert(node_index, output_schema);

        if let Some(node_name) = extension.node_name() {
            self.named_nodes.insert(node_name, node_index);
        }
        Ok(())
    }
}

fn schema_contains_all_columns(schema: &ArroyoSchemaRef, cols: &[String]) -> bool {
    cols.iter()
        .all(|c| schema.schema.fields().iter().any(|f| f.name() == c))
}

fn unwrap_col_name(expr: &Expr) -> Option<String> {
    match expr {
        Expr::Column(c) => Some(c.name.clone()),
        Expr::Alias(a) => unwrap_col_name(&a.expr),
        Expr::Cast(c) => unwrap_col_name(&c.expr),
        Expr::TryCast(c) => unwrap_col_name(&c.expr),
        Expr::ScalarFunction(sf)
            if matches!(
                sf.func.name().to_lowercase().as_str(),
                "identity" | "coalesce" | "concat" | "concat_ws"
            ) =>
        {
            // Injective single-column formatting (e.g. Hive partition path `cluster=<val>`).
            let mut found: Option<String> = None;
            for arg in &sf.args {
                if matches!(arg, Expr::Literal(_, _)) {
                    continue;
                }
                let col = unwrap_col_name(arg)?;
                if let Some(prev) = &found
                    && prev != &col
                {
                    return None;
                }
                found = Some(col);
            }
            found
        }
        _ => None,
    }
}

fn extract_key_calc_column_names(key_ext: &KeyCalculationExtension) -> Option<Vec<String>> {
    match &key_ext.keys {
        KeysOrExprs::Keys(indices) => {
            if indices.is_empty() {
                return Some(vec![]);
            }
            let LogicalPlan::Projection(proj) = &key_ext.input else {
                return None;
            };
            let mut cols = Vec::with_capacity(indices.len());
            for &idx in indices {
                let expr = proj.expr.get(idx)?;
                cols.push(unwrap_col_name(expr)?);
            }
            Some(cols)
        }
        KeysOrExprs::Exprs(exprs) => {
            let mut cols = Vec::with_capacity(exprs.len());
            for e in exprs {
                cols.push(unwrap_col_name(e)?);
            }
            Some(cols)
        }
    }
}

impl TreeNodeVisitor<'_> for PlanToGraphVisitor<'_> {
    type Node = LogicalPlan;

    fn f_down(&mut self, node: &Self::Node) -> Result<TreeNodeRecursion> {
        let LogicalPlan::Extension(Extension { node }) = node else {
            return Ok(TreeNodeRecursion::Continue);
        };

        let arroyo_extension: &dyn ArroyoExtension = node
            .try_into()
            .map_err(|e: DataFusionError| e.context("converting extension"))?;
        if arroyo_extension.transparent() {
            return Ok(TreeNodeRecursion::Continue);
        }

        if let Some(name) = arroyo_extension.node_name()
            && let Some(node_index) = self.named_nodes.get(&name)
        {
            self.add_index_to_traversal(*node_index);
            return Ok(TreeNodeRecursion::Jump);
        }

        if !node.inputs().is_empty() {
            self.traversal.push(vec![]);
        }

        Ok(TreeNodeRecursion::Continue)
    }

    // most of the work sits in post visit so that we can have the inputs of each node
    fn f_up(&mut self, node: &Self::Node) -> Result<TreeNodeRecursion> {
        let LogicalPlan::Extension(Extension { node }) = node else {
            return Ok(TreeNodeRecursion::Continue);
        };

        let arroyo_extension: &dyn ArroyoExtension = node
            .try_into()
            .map_err(|e: DataFusionError| e.context("planning extension"))?;

        if arroyo_extension.transparent() {
            return Ok(TreeNodeRecursion::Continue);
        }

        if let Some(name) = arroyo_extension.node_name()
            && self.named_nodes.contains_key(&name)
        {
            return Ok(TreeNodeRecursion::Continue);
        }

        let input_nodes = if !node.inputs().is_empty() {
            self.traversal.pop().unwrap_or_default()
        } else {
            vec![]
        };
        let arroyo_extension: &dyn ArroyoExtension = node
            .try_into()
            .map_err(|e: DataFusionError| e.context("converting extension"))?;
        self.build_extension(input_nodes, node.as_ref(), arroyo_extension)?;

        Ok(TreeNodeRecursion::Continue)
    }
}

pub(crate) struct SplitPlanOutput {
    pub(crate) partial_aggregation_plan: PhysicalPlanNode,
    pub(crate) partial_schema: ArroyoSchema,
    pub(crate) finish_plan: PhysicalPlanNode,
}
