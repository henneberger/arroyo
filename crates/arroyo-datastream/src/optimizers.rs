use crate::logical::{LogicalEdge, LogicalEdgeType, LogicalGraph};
use petgraph::prelude::*;
use petgraph::visit::NodeRef;
use std::mem;

pub trait Optimizer {
    fn optimize_once(&self, plan: &mut LogicalGraph) -> bool;

    fn optimize(&self, plan: &mut LogicalGraph) {
        loop {
            if !self.optimize_once(plan) {
                break;
            }
        }
    }
}

pub struct ChainingOptimizer {}

fn remove_in_place<N, E>(graph: &mut DiGraph<N, E>, node: NodeIndex) {
    let incoming = graph.edges_directed(node, Incoming).next().unwrap();

    let parent = incoming.source().id();
    let incoming = incoming.id();
    graph.remove_edge(incoming);

    let outgoing: Vec<_> = graph
        .edges_directed(node, Outgoing)
        .map(|e| (e.id(), e.target().id()))
        .collect();

    for (edge, target) in outgoing {
        let weight = graph.remove_edge(edge).unwrap();
        graph.add_edge(parent, target, weight);
    }

    graph.remove_node(node);
}

impl Optimizer for ChainingOptimizer {
    fn optimize_once(&self, plan: &mut LogicalGraph) -> bool {
        let node_indices: Vec<NodeIndex> = plan.node_indices().collect();

        for &node_idx in &node_indices {
            let cur = plan.node_weight(node_idx).unwrap();

            // sources can't be chained
            if cur.operator_chain.is_source() {
                continue;
            }

            let mut successors = plan.edges_directed(node_idx, Outgoing).collect::<Vec<_>>();

            if successors.len() != 1 {
                continue;
            }

            let edge = successors.remove(0);
            let edge_type = edge.weight().edge_type;

            if edge_type != LogicalEdgeType::Forward {
                continue;
            }

            let successor_idx = edge.target();

            let successor_node = plan.node_weight(successor_idx).unwrap();

            // skip if parallelism doesn't match or successor is a sink
            if cur.parallelism != successor_node.parallelism
                || successor_node.operator_chain.is_sink()
            {
                continue;
            }

            // skip successors with multiple predecessors
            if plan.edges_directed(successor_idx, Incoming).count() > 1 {
                continue;
            }

            // construct the new node
            let mut new_cur = cur.clone();

            new_cur.description = format!("{} -> {}", cur.description, successor_node.description);

            new_cur
                .operator_chain
                .operators
                .extend(successor_node.operator_chain.operators.clone());

            new_cur
                .operator_chain
                .edges
                .push(edge.weight().schema.clone());

            new_cur
                .operator_chain
                .edges
                .extend(successor_node.operator_chain.edges.clone());

            mem::swap(&mut new_cur, plan.node_weight_mut(node_idx).unwrap());

            // remove the old successor
            remove_in_place(plan, successor_idx);
            return true;
        }

        false
    }
}

/// Multi-query / multi-sink subplan CSE optimizer (`CypherLean/Materialize/StreamWorkloadOpt.lean`
/// `fuseSharedSources_sound` & `CypherLean/Materialize/StreamOpt.lean` `fuseWindowTvfs_sound`).
///
/// Merges identical non-source, non-sink single-operator nodes that share the exact same
/// operator name, serialized config, parallelism, and incoming `(source, edge)` list.
/// Running this before `ChainingOptimizer` cascades CSE through shared filter/key/aggregate
/// subplans across multiple sinks or self-joined views.
pub struct CommonSubplanOptimizer {}

impl Optimizer for CommonSubplanOptimizer {
    fn optimize_once(&self, plan: &mut LogicalGraph) -> bool {
        let node_indices: Vec<NodeIndex> = plan.node_indices().collect();

        for i in 0..node_indices.len() {
            let a_idx = node_indices[i];
            let a = plan.node_weight(a_idx).unwrap();
            if a.operator_chain.is_source()
                || a.operator_chain.is_sink()
                || a.operator_chain.operators.len() != 1
            {
                continue;
            }
            let a_incoming: Vec<(NodeIndex, LogicalEdge)> = plan
                .edges_directed(a_idx, Incoming)
                .map(|e| (e.source(), e.weight().clone()))
                .collect();
            if a_incoming.is_empty() {
                continue;
            }
            let a_op = &a.operator_chain.operators[0];

            for &b_idx in &node_indices[i + 1..] {
                let b = plan.node_weight(b_idx).unwrap();
                if b.operator_chain.is_source()
                    || b.operator_chain.is_sink()
                    || b.operator_chain.operators.len() != 1
                    || a.parallelism != b.parallelism
                {
                    continue;
                }
                let b_op = &b.operator_chain.operators[0];
                if a_op.operator_name != b_op.operator_name
                    || a_op.operator_config != b_op.operator_config
                {
                    continue;
                }

                let b_incoming: Vec<(NodeIndex, LogicalEdge)> = plan
                    .edges_directed(b_idx, Incoming)
                    .map(|e| (e.source(), e.weight().clone()))
                    .collect();
                if a_incoming != b_incoming {
                    continue;
                }

                // Merge b_idx into a_idx: redirect all outgoing edges of b_idx to a_idx.
                let outgoing: Vec<_> = plan
                    .edges_directed(b_idx, Outgoing)
                    .map(|e| (e.id(), e.target()))
                    .collect();
                for (edge_id, target) in outgoing {
                    let weight = plan.remove_edge(edge_id).unwrap();
                    plan.add_edge(a_idx, target, weight);
                }
                plan.remove_node(b_idx);
                return true;
            }
        }

        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::logical::{LogicalEdge, LogicalNode, OperatorName};
    use arrow_schema::{DataType, Field};
    use arroyo_rpc::df::ArroyoSchema;
    use std::sync::Arc;

    fn node(id: u32, operator_id: &str, name: OperatorName) -> LogicalNode {
        LogicalNode::single(
            id,
            operator_id.to_string(),
            name,
            vec![],
            operator_id.to_string(),
            1,
        )
    }

    fn schema(name: &str) -> Arc<ArroyoSchema> {
        Arc::new(ArroyoSchema::from_fields(vec![Field::new(
            name,
            DataType::Int64,
            false,
        )]))
    }

    #[test]
    fn preserves_edges_when_merging_into_chain() {
        let mut graph = LogicalGraph::new();

        // Reverse-topological insertion makes B merge with C before A merges with B.
        let c = graph.add_node(node(2, "c", OperatorName::ArrowValue));
        let b = graph.add_node(node(1, "b", OperatorName::ExpressionWatermark));
        let a = graph.add_node(node(0, "a", OperatorName::ArrowValue));

        let ab_schema = schema("a_to_b");
        let bc_schema = schema("b_to_c");

        graph.add_edge(
            a,
            b,
            LogicalEdge {
                edge_type: LogicalEdgeType::Forward,
                schema: ab_schema.clone(),
            },
        );
        graph.add_edge(
            b,
            c,
            LogicalEdge {
                edge_type: LogicalEdgeType::Forward,
                schema: bc_schema.clone(),
            },
        );

        ChainingOptimizer {}.optimize(&mut graph);

        assert_eq!(graph.node_count(), 1);
        let chain = &graph.node_weights().next().unwrap().operator_chain;
        assert_eq!(
            chain
                .operators
                .iter()
                .map(|operator| operator.operator_id.as_str())
                .collect::<Vec<_>>(),
            vec!["a", "b", "c"]
        );
        assert_eq!(chain.edges, vec![ab_schema, bc_schema]);
    }

    #[test]
    fn merges_common_subplans_cascading() {
        let mut graph = LogicalGraph::new();
        let src = graph.add_node(node(0, "src", OperatorName::ConnectorSource));
        let k1 = graph.add_node(node(1, "key_1", OperatorName::ArrowKey));
        let k2 = graph.add_node(node(2, "key_2", OperatorName::ArrowKey));
        let a1 = graph.add_node(node(3, "agg_1", OperatorName::TumblingWindowAggregate));
        let a2 = graph.add_node(node(4, "agg_2", OperatorName::TumblingWindowAggregate));
        let sink1 = graph.add_node(node(5, "sink_1", OperatorName::ConnectorSink));
        let sink2 = graph.add_node(node(6, "sink_2", OperatorName::ConnectorSink));

        let s = schema("x");
        graph.add_edge(src, k1, LogicalEdge { edge_type: LogicalEdgeType::Forward, schema: s.clone() });
        graph.add_edge(src, k2, LogicalEdge { edge_type: LogicalEdgeType::Forward, schema: s.clone() });
        graph.add_edge(k1, a1, LogicalEdge { edge_type: LogicalEdgeType::Shuffle, schema: s.clone() });
        graph.add_edge(k2, a2, LogicalEdge { edge_type: LogicalEdgeType::Shuffle, schema: s.clone() });
        graph.add_edge(a1, sink1, LogicalEdge { edge_type: LogicalEdgeType::Forward, schema: s.clone() });
        graph.add_edge(a2, sink2, LogicalEdge { edge_type: LogicalEdgeType::Forward, schema: s });

        CommonSubplanOptimizer {}.optimize(&mut graph);

        // k1+k2 merged into 1 key node, then a1+a2 merged into 1 aggregate node;
        // sinks remain distinct -> 1 src + 1 key + 1 agg + 2 sinks = 5 nodes.
        assert_eq!(graph.node_count(), 5);
    }
}
