use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{Column, DFSchemaRef, JoinType, Result, ScalarValue};
use datafusion::functions_aggregate::expr_fn::{count, max, min, sum};
use datafusion::logical_expr::{
    Aggregate, BinaryExpr, Case, Distinct, Expr, ExprSchemable, Extension, Filter, Join,
    LogicalPlan, Operator, Projection, Sort, Volatility, Window, WindowFunctionDefinition, lit,
};
use datafusion::optimizer::optimize_projections::OptimizeProjections;
use datafusion::optimizer::{ApplyOrder, OptimizerConfig, OptimizerRule};
use unicase::UniCase;

use crate::ArroyoSchemaProvider;
use crate::tables::{FieldSpec, Table};

/// Split a boolean expression on top-level `AND` into conjuncts.
pub(crate) fn split_conjuncts(expr: &Expr) -> Vec<Expr> {
    let mut out = Vec::new();
    fn rec(e: &Expr, out: &mut Vec<Expr>) {
        match e {
            Expr::BinaryExpr(BinaryExpr {
                left,
                op: Operator::And,
                right,
            }) => {
                rec(left, out);
                rec(right, out);
            }
            _ => out.push(e.clone()),
        }
    }
    rec(expr, &mut out);
    out
}

/// Join a non-empty list of conjuncts with `AND`.
pub(crate) fn combine_conjuncts(conjuncts: Vec<Expr>) -> Option<Expr> {
    conjuncts.into_iter().reduce(|acc, e| acc.and(e))
}

fn is_non_null_literal(expr: &Expr) -> Option<&ScalarValue> {
    match expr {
        Expr::Literal(sv, _) if !sv.is_null() => Some(sv),
        _ => None,
    }
}

fn extract_col_lit_eq(expr: &Expr) -> Option<(Column, ScalarValue)> {
    let Expr::BinaryExpr(BinaryExpr {
        left,
        op: Operator::Eq,
        right,
    }) = expr
    else {
        return None;
    };
    match (left.as_ref(), right.as_ref()) {
        (Expr::Column(c), r) => is_non_null_literal(r).map(|sv| (c.clone(), sv.clone())),
        (l, Expr::Column(c)) => is_non_null_literal(l).map(|sv| (c.clone(), sv.clone())),
        _ => None,
    }
}

fn extract_col_col_eq(expr: &Expr) -> Option<(Column, Column)> {
    let Expr::BinaryExpr(BinaryExpr {
        left,
        op: Operator::Eq,
        right,
    }) = expr
    else {
        return None;
    };
    match (left.as_ref(), right.as_ref()) {
        (Expr::Column(l), Expr::Column(r)) if l != r => Some((l.clone(), r.clone())),
        _ => None,
    }
}

fn contains_col_lit_eq(conjuncts: &[Expr], col: &Column, val: &ScalarValue) -> bool {
    conjuncts
        .iter()
        .any(|c| matches!(extract_col_lit_eq(c), Some((ref c2, ref v2)) if c2 == col && v2 == val))
}

fn collect_top_level_predicates(plan: &LogicalPlan) -> Vec<Expr> {
    let mut out = Vec::new();
    let mut cur = plan;
    loop {
        match cur {
            LogicalPlan::Filter(f) => {
                out.extend(split_conjuncts(&f.predicate));
                cur = f.input.as_ref();
            }
            LogicalPlan::SubqueryAlias(sa) => {
                cur = sa.input.as_ref();
            }
            _ => break,
        }
    }
    out
}

/// If `expr` is a single-column comparison/range/IN-list predicate over non-null literals
/// (`col op lit`, `lit op col`, `col BETWEEN lit1 AND lit2`, `col IN (lit1, ...)`),
/// returns the referenced column.
fn extract_propagatable_single_col_pred(expr: &Expr) -> Option<Column> {
    match expr {
        Expr::BinaryExpr(BinaryExpr { left, op, right })
            if matches!(
                op,
                Operator::Eq
                    | Operator::NotEq
                    | Operator::Lt
                    | Operator::LtEq
                    | Operator::Gt
                    | Operator::GtEq
            ) =>
        {
            match (left.as_ref(), right.as_ref()) {
                (Expr::Column(c), r) if is_non_null_literal(r).is_some() => Some(c.clone()),
                (l, Expr::Column(c)) if is_non_null_literal(l).is_some() => Some(c.clone()),
                _ => None,
            }
        }
        Expr::Between(b)
            if !b.negated
                && is_non_null_literal(&b.low).is_some()
                && is_non_null_literal(&b.high).is_some() =>
        {
            match b.expr.as_ref() {
                Expr::Column(c) => Some(c.clone()),
                _ => None,
            }
        }
        Expr::InList(il)
            if !il.negated
                && !il.list.is_empty()
                && il.list.iter().all(|item| is_non_null_literal(item).is_some()) =>
        {
            match il.expr.as_ref() {
                Expr::Column(c) => Some(c.clone()),
                _ => None,
            }
        }
        _ => None,
    }
}

fn substitute_single_col(expr: &Expr, target_col: &Column) -> Expr {
    expr.clone()
        .transform_up(|e| match e {
            Expr::Column(_) => Ok(Transformed::yes(Expr::Column(target_col.clone()))),
            other => Ok(Transformed::no(other)),
        })
        .map(|t| t.data)
        .unwrap_or_else(|_| expr.clone())
}

/// Resolve a column reference against a plan's schema so qualifiers match.
fn resolve_column(plan: &LogicalPlan, col: &Column) -> Option<Column> {
    plan.schema()
        .qualified_field_from_column(col)
        .ok()
        .map(|(q, f)| Column::new(q.cloned(), f.name()))
}

/// Inline single-consumer `CREATE VIEW` definitions before logical optimization
/// (`CypherLean/Optimize/DerivedFlatten.lean`, `CteOpt.lean`).
///
/// Replaces `TableScan(view)` with `SubqueryAlias(view, raw_plan)` when the view is
/// referenced only once across the SQL program and shares the same `updating_ttl`,
/// allowing all downstream DataFusion rules (filter pushdown, column pruning, equijoin
/// constant propagation, lookup pre-agg pushdown) to optimize through the view boundary.
#[derive(Debug)]
pub struct InlineSingleUseViews {
    views: HashMap<UniCase<String>, LogicalPlan>,
}

impl InlineSingleUseViews {
    pub fn new(schema_provider: &ArroyoSchemaProvider) -> Self {
        let mut views = HashMap::new();
        for (name, table) in schema_provider.tables() {
            if schema_provider.single_use_views.contains(name)
                && let Table::TableFromQuery {
                    raw_plan: Some(raw),
                    ttl,
                    ..
                } = table
                && *ttl == schema_provider.planning_options.ttl
            {
                views.insert(name.clone(), raw.clone());
            }
        }
        Self { views }
    }
}

impl OptimizerRule for InlineSingleUseViews {
    fn name(&self) -> &str {
        "arroyo_inline_single_use_views"
    }

    fn apply_order(&self) -> Option<ApplyOrder> {
        Some(ApplyOrder::TopDown)
    }

    fn supports_rewrite(&self) -> bool {
        true
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        _config: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        if self.views.is_empty() {
            return Ok(Transformed::no(plan));
        }
        let LogicalPlan::TableScan(ts) = plan else {
            return Ok(Transformed::no(plan));
        };
        if ts.projection.is_some() || !ts.filters.is_empty() || ts.fetch.is_some() {
            return Ok(Transformed::no(LogicalPlan::TableScan(ts)));
        }
        let key = UniCase::new(ts.table_name.table().to_string());
        let Some(raw_plan) = self.views.get(&key) else {
            return Ok(Transformed::no(LogicalPlan::TableScan(ts)));
        };
        let aliased = LogicalPlan::SubqueryAlias(
            datafusion::logical_expr::SubqueryAlias::try_new(
                Arc::new(raw_plan.clone()),
                ts.table_name.clone(),
            )?,
        );
        if aliased.schema().fields().len() != ts.projected_schema.fields().len() {
            return Ok(Transformed::no(LogicalPlan::TableScan(ts)));
        }
        Ok(Transformed::yes(aliased))
    }
}

/// Equivalence-class constant propagation (`CypherLean/Optimize/ConstProp.lean`).
///
/// 1. Within a `Filter`, propagates `a = b AND a = c` (non-null literal `c`) to also
///    emit `b = c`.
/// 2. Across `Inner` (both directions), `Left` (left → right), and `Right` (right → left)
///    equijoins, propagates `l = c` across `l = r` into a `Filter` on the opposite input
///    so streaming join state only buffers matching keys.
#[derive(Debug, Default)]
pub struct PropagateEquijoinConstants;

impl OptimizerRule for PropagateEquijoinConstants {
    fn name(&self) -> &str {
        "arroyo_propagate_equijoin_constants"
    }

    fn apply_order(&self) -> Option<ApplyOrder> {
        Some(ApplyOrder::TopDown)
    }

    fn supports_rewrite(&self) -> bool {
        true
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        _config: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        match plan {
            LogicalPlan::Filter(filter) => {
                let mut conjuncts = split_conjuncts(&filter.predicate);
                let mut eq_edges: HashMap<Column, Vec<Column>> = HashMap::new();
                let mut consts: Vec<(Column, ScalarValue)> = Vec::new();

                for c in &conjuncts {
                    if let Some((a, b)) = extract_col_col_eq(c) {
                        eq_edges.entry(a.clone()).or_default().push(b.clone());
                        eq_edges.entry(b).or_default().push(a);
                    } else if let Some((col, val)) = extract_col_lit_eq(c) {
                        consts.push((col, val));
                    }
                }

                if eq_edges.is_empty() || consts.is_empty() {
                    return Ok(Transformed::no(LogicalPlan::Filter(filter)));
                }

                // BFS from each constant-bound column along column-equality edges.
                let mut added = false;
                for (start_col, val) in consts {
                    let mut visited: HashSet<Column> = HashSet::new();
                    let mut stack = vec![start_col.clone()];
                    visited.insert(start_col);
                    while let Some(curr) = stack.pop() {
                        if let Some(neighbors) = eq_edges.get(&curr) {
                            for next in neighbors {
                                if visited.insert(next.clone()) {
                                    if !contains_col_lit_eq(&conjuncts, next, &val) {
                                        conjuncts.push(
                                            Expr::Column(next.clone())
                                                .eq(Expr::Literal(val.clone(), None)),
                                        );
                                        added = true;
                                    }
                                    stack.push(next.clone());
                                }
                            }
                        }
                    }
                }

                if !added {
                    return Ok(Transformed::no(LogicalPlan::Filter(filter)));
                }

                let new_pred = combine_conjuncts(conjuncts).expect("non-empty conjuncts");
                Ok(Transformed::yes(LogicalPlan::Filter(Filter::try_new(
                    new_pred,
                    filter.input,
                )?)))
            }
            LogicalPlan::Join(mut join) => {
                if join.on.is_empty() {
                    return Ok(Transformed::no(LogicalPlan::Join(join)));
                }

                let propagate_l_to_r =
                    matches!(join.join_type, JoinType::Inner | JoinType::Left);
                let propagate_r_to_l =
                    matches!(join.join_type, JoinType::Inner | JoinType::Right);

                if !propagate_l_to_r && !propagate_r_to_l {
                    return Ok(Transformed::no(LogicalPlan::Join(join)));
                }

                let mut changed = false;

                if propagate_l_to_r {
                    let left_preds = collect_top_level_predicates(&join.left);
                    let right_existing = collect_top_level_predicates(&join.right);
                    let mut right_new_preds = Vec::new();
                    for (l_expr, r_expr) in &join.on {
                        if let (Expr::Column(l_col), Expr::Column(r_col)) = (l_expr, r_expr) {
                            let resolved_l = resolve_column(&join.left, l_col);
                            let resolved_r = resolve_column(&join.right, r_col);
                            if let (Some(rl), Some(rr)) = (resolved_l, resolved_r) {
                                for pred in &left_preds {
                                    if let Some(c) = extract_propagatable_single_col_pred(pred) {
                                        let c_resolved = resolve_column(&join.left, &c)
                                            .unwrap_or(c);
                                        if c_resolved == rl {
                                            let mapped = substitute_single_col(pred, &rr);
                                            if !right_existing.contains(&mapped)
                                                && !right_new_preds.contains(&mapped)
                                            {
                                                right_new_preds.push(mapped);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if let Some(pred) = combine_conjuncts(right_new_preds) {
                        join.right = Arc::new(LogicalPlan::Filter(Filter::try_new(
                            pred,
                            join.right,
                        )?));
                        changed = true;
                    }
                }

                if propagate_r_to_l {
                    let right_preds = collect_top_level_predicates(&join.right);
                    let left_existing = collect_top_level_predicates(&join.left);
                    let mut left_new_preds = Vec::new();
                    for (l_expr, r_expr) in &join.on {
                        if let (Expr::Column(l_col), Expr::Column(r_col)) = (l_expr, r_expr) {
                            let resolved_l = resolve_column(&join.left, l_col);
                            let resolved_r = resolve_column(&join.right, r_col);
                            if let (Some(rl), Some(rr)) = (resolved_l, resolved_r) {
                                for pred in &right_preds {
                                    if let Some(c) = extract_propagatable_single_col_pred(pred) {
                                        let c_resolved = resolve_column(&join.right, &c)
                                            .unwrap_or(c);
                                        if c_resolved == rr {
                                            let mapped = substitute_single_col(pred, &rl);
                                            if !left_existing.contains(&mapped)
                                                && !left_new_preds.contains(&mapped)
                                            {
                                                left_new_preds.push(mapped);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if let Some(pred) = combine_conjuncts(left_new_preds) {
                        join.left =
                            Arc::new(LogicalPlan::Filter(Filter::try_new(pred, join.left)?));
                        changed = true;
                    }
                }

                if changed {
                    Ok(Transformed::yes(LogicalPlan::Join(join)))
                } else {
                    Ok(Transformed::no(LogicalPlan::Join(join)))
                }
            }
            other => Ok(Transformed::no(other)),
        }
    }
}

/// Invert simple `CASE WHEN p THEN c1 ELSE c2 END = target` predicates inside `Filter`
/// (`CypherLean/Optimize/CasePredicateInvert.lean`) and fold `IS [NOT] NULL` on
/// schema-non-nullable columns (`CypherLean/Optimize/NotNullFold.lean`).
#[derive(Debug, Default)]
pub struct SimplifyStreamingPredicates;

fn try_invert_case_eq(case: &Case, target: &ScalarValue) -> Option<Expr> {
    // Only handle searched CASE (`CASE WHEN p THEN c1 [ELSE c2] END`) with a single WHEN arm
    // and non-null literal branch results.
    if case.expr.is_some() || case.when_then_expr.len() != 1 {
        return None;
    }
    let (when_expr, then_expr) = &case.when_then_expr[0];
    let then_val = is_non_null_literal(then_expr)?;

    match &case.else_expr {
        Some(else_expr) => {
            let else_val = is_non_null_literal(else_expr)?;
            match (then_val == target, else_val == target) {
                (true, false) => Some((**when_expr).clone()),
                (false, true) => Some(Expr::IsNotTrue(when_expr.clone())),
                (true, true) => Some(lit(true)),
                (false, false) => Some(lit(false)),
            }
        }
        None => {
            // Implicit ELSE NULL: NULL = target is NULL (rejected by Filter).
            if then_val == target {
                Some((**when_expr).clone())
            } else {
                Some(lit(false))
            }
        }
    }
}

fn rewrite_filter_expr(expr: Expr, schema: &DFSchemaRef) -> Result<Transformed<Expr>> {
    let mut changed = false;
    let mut new_conjuncts = Vec::new();

    for conjunct in split_conjuncts(&expr) {
        // 1. CasePredicateInvert on top-level Filter conjuncts (where FALSE and NULL both reject).
        let conjunct = match &conjunct {
            Expr::BinaryExpr(BinaryExpr {
                left,
                op: Operator::Eq,
                right,
            }) => {
                if let (Expr::Case(case), Some(target)) =
                    (left.as_ref(), is_non_null_literal(right))
                    && let Some(inverted) = try_invert_case_eq(case, target)
                {
                    changed = true;
                    inverted
                } else if let (Some(target), Expr::Case(case)) =
                    (is_non_null_literal(left), right.as_ref())
                    && let Some(inverted) = try_invert_case_eq(case, target)
                {
                    changed = true;
                    inverted
                } else {
                    conjunct
                }
            }
            _ => conjunct,
        };

        // 2. NotNullFold anywhere inside the conjunct (always exact in 3VL).
        let folded = conjunct.transform_up(|e| match &e {
            Expr::IsNotNull(inner) if matches!(inner.as_ref(), Expr::Column(_)) => {
                if let Ok(false) = inner.nullable(schema) {
                    return Ok(Transformed::yes(lit(true)));
                }
                Ok(Transformed::no(e))
            }
            Expr::IsNull(inner) if matches!(inner.as_ref(), Expr::Column(_)) => {
                if let Ok(false) = inner.nullable(schema) {
                    return Ok(Transformed::yes(lit(false)));
                }
                Ok(Transformed::no(e))
            }
            _ => Ok(Transformed::no(e)),
        })?;
        if folded.transformed {
            changed = true;
        }
        new_conjuncts.push(folded.data);
    }

    let combined = combine_conjuncts(new_conjuncts).expect("non-empty conjuncts");
    if changed {
        Ok(Transformed::yes(combined))
    } else {
        Ok(Transformed::no(combined))
    }
}

impl OptimizerRule for SimplifyStreamingPredicates {
    fn name(&self) -> &str {
        "arroyo_simplify_streaming_predicates"
    }

    fn apply_order(&self) -> Option<ApplyOrder> {
        Some(ApplyOrder::BottomUp)
    }

    fn supports_rewrite(&self) -> bool {
        true
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        _config: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        let LogicalPlan::Filter(filter) = plan else {
            return Ok(Transformed::no(plan));
        };
        let schema = filter.input.schema().clone();
        let rewritten = rewrite_filter_expr(filter.predicate, &schema)?;
        if rewritten.transformed {
            Ok(Transformed::yes(LogicalPlan::Filter(Filter::try_new(
                rewritten.data,
                filter.input,
            )?)))
        } else {
            Ok(Transformed::no(LogicalPlan::Filter(Filter::try_new(
                rewritten.data,
                filter.input,
            )?)))
        }
    }
}

#[derive(Debug, Clone)]
enum RequiredScanCols {
    /// Keep all columns on the TableScan (e.g. updating tables or memory tables).
    All,
    /// Ensure at least these column indices remain in the TableScan projection
    /// (e.g. watermark / event-time columns needed by SourceRewriter / WatermarkNode).
    Indices(Vec<usize>),
}

/// Timestamp- and streaming-safe column pruning (`CypherLean/Materialize/StreamStateOpt.lean`
/// `joinStatePrune_sound`, `CypherLean/Optimize/ColumnPrune.lean`).
///
/// Runs DataFusion's `OptimizeProjections` to prune unused columns across joins, aggregates,
/// unions, and scans, while preserving columns required by Arroyo's streaming rewriters
/// (watermark fields, virtual watermark dependencies, updating/memory table schemas, and
/// lookup table schemas).
#[derive(Debug)]
pub struct StreamingOptimizeProjections {
    required_cols: HashMap<UniCase<String>, RequiredScanCols>,
    lookup_tables: HashSet<UniCase<String>>,
}

impl StreamingOptimizeProjections {
    pub fn new(schema_provider: &ArroyoSchemaProvider) -> Self {
        let mut required_cols = HashMap::new();
        let mut lookup_tables = HashSet::new();

        for (name, table) in schema_provider.tables() {
            match table {
                Table::ConnectorTable(ct) => {
                    let mut needed = BTreeSet::new();
                    let mut add_field_and_deps = |field_name: &str| {
                        if let Some((idx, spec)) = ct
                            .fields
                            .iter()
                            .enumerate()
                            .find(|(_, f)| f.field().name() == field_name)
                        {
                            needed.insert(idx);
                            if let FieldSpec::Virtual { expression, .. } = spec {
                                for col in expression.column_refs() {
                                    if let Some(dep_idx) = ct
                                        .fields
                                        .iter()
                                        .position(|f| f.field().name() == &col.name)
                                    {
                                        needed.insert(dep_idx);
                                    }
                                }
                            }
                        }
                    };
                    if let Some(wm) = &ct.watermark_field {
                        add_field_and_deps(wm);
                    }
                    if let Some(et) = &ct.event_time_field {
                        add_field_and_deps(et);
                    }
                    if !needed.is_empty() {
                        required_cols.insert(
                            name.clone(),
                            RequiredScanCols::Indices(needed.into_iter().collect()),
                        );
                    }
                }
                Table::MemoryTable { .. } | Table::TableFromQuery { .. } => {
                    required_cols.insert(name.clone(), RequiredScanCols::All);
                }
                Table::LookupTable(_) => {
                    lookup_tables.insert(name.clone());
                }
                Table::PreviewSink { .. } => {}
            }
        }

        Self {
            required_cols,
            lookup_tables,
        }
    }

    fn plan_has_lookup_table(&self, plan: &LogicalPlan) -> bool {
        if self.lookup_tables.is_empty() {
            return false;
        }
        plan.exists(|p| {
            Ok(matches!(
                p,
                LogicalPlan::TableScan(ts)
                    if self.lookup_tables.contains(&UniCase::new(ts.table_name.table().to_string()))
            ))
        })
        .unwrap_or(false)
    }

    /// Restore any streaming-required columns that `OptimizeProjections` pruned from a
    /// `TableScan`, wrapping the scan in a `Projection` back to the pruned schema so
    /// downstream joins/aggregates still operate on the narrower width.
    fn restore_required_scan_cols(&self, plan: LogicalPlan) -> Result<LogicalPlan> {
        let transformed = plan.transform_up(|node| {
            let LogicalPlan::TableScan(mut ts) = node else {
                return Ok(Transformed::no(node));
            };
            let key = UniCase::new(ts.table_name.table().to_string());
            let Some(req) = self.required_cols.get(&key) else {
                return Ok(Transformed::no(LogicalPlan::TableScan(ts)));
            };
            let Some(current_proj) = ts.projection.clone() else {
                return Ok(Transformed::no(LogicalPlan::TableScan(ts)));
            };

            let new_proj: Option<Vec<usize>> = match req {
                RequiredScanCols::All => None,
                RequiredScanCols::Indices(indices) => {
                    if indices.iter().all(|i| current_proj.contains(i)) {
                        return Ok(Transformed::no(LogicalPlan::TableScan(ts)));
                    }
                    let mut merged: BTreeSet<usize> = current_proj.iter().copied().collect();
                    merged.extend(indices.iter().copied());
                    Some(merged.into_iter().collect())
                }
            };

            let target_schema = ts.projected_schema.clone();
            let proj_exprs: Vec<Expr> = target_schema
                .iter()
                .map(|(q, f)| Expr::Column(Column::new(q.cloned(), f.name())))
                .collect();

            ts.projection = new_proj;
            let restored_scan = LogicalPlan::TableScan(datafusion::logical_expr::TableScan::try_new(
                ts.table_name,
                ts.source,
                ts.projection,
                ts.filters,
                ts.fetch,
            )?);

            let wrapped = LogicalPlan::Projection(Projection::try_new_with_schema(
                proj_exprs,
                Arc::new(restored_scan),
                target_schema,
            )?);
            Ok(Transformed::yes(wrapped))
        })?;
        Ok(transformed.data)
    }
}

impl OptimizerRule for StreamingOptimizeProjections {
    fn name(&self) -> &str {
        "arroyo_streaming_optimize_projections"
    }

    fn supports_rewrite(&self) -> bool {
        true
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        config: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        // LookupJoin expects LookupSource directly on the right side of the join without
        // intermediate projections or schema narrowing, so skip when a lookup table is present.
        if self.plan_has_lookup_table(&plan) {
            return Ok(Transformed::no(plan));
        }
        let optimized = OptimizeProjections::new().rewrite(plan, config)?;
        if !optimized.transformed {
            return Ok(optimized);
        }
        let restored = self.restore_required_scan_cols(optimized.data)?;
        Ok(Transformed::yes(restored))
    }
}

fn is_pure_pushable_expr(expr: &Expr) -> bool {
    let mut pure = true;
    let _ = expr.apply(|e| {
        match e {
            Expr::ScalarFunction(sf) => {
                if matches!(sf.func.signature().volatility, Volatility::Volatile)
                    || matches!(
                        sf.func.name(),
                        "tumble" | "hop" | "session" | "unnest" | "metadata" | "row_time"
                    )
                {
                    pure = false;
                    return Ok(TreeNodeRecursion::Stop);
                }
            }
            Expr::AggregateFunction(_)
            | Expr::WindowFunction(_)
            | Expr::ScalarSubquery(_)
            | Expr::Exists(_)
            | Expr::InSubquery(_)
            | Expr::Unnest(_)
            | Expr::Placeholder(_) => {
                pure = false;
                return Ok(TreeNodeRecursion::Stop);
            }
            _ => {}
        }
        Ok(TreeNodeRecursion::Continue)
    });
    pure
}

fn substitute_cols_from_projection(
    expr: &Expr,
    proj: &Projection,
) -> Option<Expr> {
    let mut col_map: HashMap<(Option<String>, String), Expr> = HashMap::new();
    let mut unqualified_map: HashMap<String, Option<Expr>> = HashMap::new();

    for ((qual, field), proj_expr) in proj.schema.iter().zip(proj.expr.iter()) {
        let stripped = proj_expr.clone().unalias();
        let key = (qual.map(|q| q.to_string()), field.name().clone());
        col_map.insert(key, stripped.clone());
        unqualified_map
            .entry(field.name().clone())
            .and_modify(|slot| *slot = None)
            .or_insert(Some(stripped));
    }

    let mut failed = false;
    let rewritten = expr
        .clone()
        .transform_up(|e| match e {
            Expr::Column(c) => {
                let replacement = if let Some(rel) = &c.relation {
                    col_map.get(&(Some(rel.to_string()), c.name.clone())).cloned()
                } else {
                    unqualified_map
                        .get(&c.name)
                        .and_then(|opt| opt.clone())
                };
                match replacement {
                    Some(rep) if is_pure_pushable_expr(&rep) => Ok(Transformed::yes(rep)),
                    _ => {
                        failed = true;
                        Ok(Transformed::no(Expr::Column(c)))
                    }
                }
            }
            other => Ok(Transformed::no(other)),
        })
        .ok()?;

    if failed || !is_pure_pushable_expr(&rewritten.data) {
        return None;
    }

    // Verify all referenced columns exist in projection input schema.
    for col in rewritten.data.column_refs() {
        if proj.input.schema().qualified_field_from_column(col).is_err() {
            return None;
        }
    }
    Some(rewritten.data)
}

/// Post-rewrite filter pushdown & merging (`CypherLean/Optimize/DerivedFlatten.lean` &
/// `CypherLean/Optimize/ProjPushPrune.lean` `pushFilterIntoDerived_sound`).
///
/// After `ArroyoRewriter` inlines views (`TableFromQuery` / `MemoryTable`) and inserts
/// timestamp/key projections, pushes pure filter conjuncts below `Projection` and
/// `SubqueryAlias` nodes and merges adjacent `Filter` nodes so rows are filtered before
/// computing downstream projection expressions.
pub(crate) fn post_rewrite_pushdown_filters(plan: LogicalPlan) -> Result<LogicalPlan> {
    let mut current = plan;
    for _ in 0..8 {
        let res = current.transform_down(|node| match node {
            // Merge adjacent Filters: Filter(p1, Filter(p2, input)) -> Filter(p1 AND p2, input)
            LogicalPlan::Filter(outer) => match outer.input.as_ref() {
                LogicalPlan::Filter(inner) => {
                    let combined = outer.predicate.and(inner.predicate.clone());
                    Ok(Transformed::yes(LogicalPlan::Filter(Filter::try_new(
                        combined,
                        inner.input.clone(),
                    )?)))
                }
                LogicalPlan::Projection(proj) => {
                    let mut pushed = Vec::new();
                    let mut kept = Vec::new();
                    for c in split_conjuncts(&outer.predicate) {
                        if let Some(rewritten) = substitute_cols_from_projection(&c, proj) {
                            pushed.push(rewritten);
                        } else {
                            kept.push(c);
                        }
                    }
                    if pushed.is_empty() {
                        return Ok(Transformed::no(LogicalPlan::Filter(outer)));
                    }
                    let pushed_pred = combine_conjuncts(pushed).expect("non-empty pushed");
                    let new_input = Arc::new(LogicalPlan::Filter(Filter::try_new(
                        pushed_pred,
                        proj.input.clone(),
                    )?));
                    let new_proj = LogicalPlan::Projection(Projection::try_new_with_schema(
                        proj.expr.clone(),
                        new_input,
                        proj.schema.clone(),
                    )?);
                    let final_plan = if let Some(kept_pred) = combine_conjuncts(kept) {
                        LogicalPlan::Filter(Filter::try_new(kept_pred, Arc::new(new_proj))?)
                    } else {
                        new_proj
                    };
                    Ok(Transformed::yes(final_plan))
                }
                LogicalPlan::SubqueryAlias(sa) => {
                    // Rewrite column qualifiers from SubqueryAlias to its input schema.
                    let mut failed = false;
                    let rewritten_pred = outer.predicate.clone().transform_up(|e| match e {
                        Expr::Column(c) => {
                            if let Ok(idx) = sa.schema.index_of_column(&c) {
                                let (q, f) = sa.input.schema().qualified_field(idx);
                                Ok(Transformed::yes(Expr::Column(Column::new(
                                    q.cloned(),
                                    f.name(),
                                ))))
                            } else {
                                failed = true;
                                Ok(Transformed::no(Expr::Column(c)))
                            }
                        }
                        other => Ok(Transformed::no(other)),
                    })?;
                    if failed {
                        return Ok(Transformed::no(LogicalPlan::Filter(outer)));
                    }
                    let new_input = Arc::new(LogicalPlan::Filter(Filter::try_new(
                        rewritten_pred.data,
                        sa.input.clone(),
                    )?));
                    let new_sa = LogicalPlan::SubqueryAlias(
                        datafusion::logical_expr::SubqueryAlias::try_new(
                            new_input,
                            sa.alias.clone(),
                        )?,
                    );
                    Ok(Transformed::yes(new_sa))
                }
                _ => Ok(Transformed::no(LogicalPlan::Filter(outer))),
            },
            other => Ok(Transformed::no(other)),
        })?;
        current = res.data;
        if !res.transformed {
            break;
        }
    }
    Ok(current)
}

/// Eliminate redundant `DISTINCT` over an `Aggregate` (`CypherLean/Optimize/DistinctTopK.lean`).
///
/// Must run before `ReplaceDistinctWithAggregate`. When `DISTINCT` sits directly above an
/// `Aggregate` (or a `Projection` that preserves all `group_expr` columns of an `Aggregate`,
/// including any window column), every row is already unique and `DISTINCT` is a no-op.
#[derive(Debug, Default)]
pub struct EliminateRedundantDistinct;

/// Returns a set of columns that are guaranteed to uniquely identify every output row
/// of `plan` (currently derived from an underlying `Aggregate`'s full `group_expr` list,
/// preserved through `Filter`, `SubqueryAlias`, and key-preserving `Projection`s).
fn unique_key_columns(plan: &LogicalPlan) -> Option<HashSet<Column>> {
    match plan {
        LogicalPlan::Aggregate(agg) => {
            let cols = (0..agg.group_expr.len())
                .map(|i| {
                    let (q, f) = agg.schema.qualified_field(i);
                    Column::new(q.cloned(), f.name())
                })
                .collect();
            Some(cols)
        }
        LogicalPlan::Filter(f) => unique_key_columns(&f.input),
        LogicalPlan::SubqueryAlias(sa) => {
            let child_keys = unique_key_columns(&sa.input)?;
            let mut out = HashSet::new();
            for c in child_keys {
                let idx = sa.input.schema().index_of_column(&c).ok()?;
                let (q, f) = sa.schema.qualified_field(idx);
                out.insert(Column::new(q.cloned(), f.name()));
            }
            Some(out)
        }
        LogicalPlan::Projection(proj) => {
            let child_keys = unique_key_columns(&proj.input)?;
            let mut out = HashSet::new();
            for req in &child_keys {
                let mut mapped = None;
                for (i, expr) in proj.expr.iter().enumerate() {
                    if let Expr::Column(c) = expr.clone().unalias()
                        && let Ok((q, f)) = proj.input.schema().qualified_field_from_column(&c)
                        && Column::new(q.cloned(), f.name()) == *req
                    {
                        let (oq, of) = proj.schema.qualified_field(i);
                        mapped = Some(Column::new(oq.cloned(), of.name()));
                        break;
                    }
                }
                out.insert(mapped?);
            }
            Some(out)
        }
        _ => None,
    }
}

impl OptimizerRule for EliminateRedundantDistinct {
    fn name(&self) -> &str {
        "arroyo_eliminate_redundant_distinct"
    }

    fn apply_order(&self) -> Option<ApplyOrder> {
        Some(ApplyOrder::BottomUp)
    }

    fn supports_rewrite(&self) -> bool {
        true
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        _config: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        let LogicalPlan::Distinct(Distinct::All(input)) = plan else {
            return Ok(Transformed::no(plan));
        };

        if unique_key_columns(&input).is_some() {
            Ok(Transformed::yes(Arc::unwrap_or_clone(input)))
        } else {
            Ok(Transformed::no(LogicalPlan::Distinct(Distinct::All(input))))
        }
    }
}

/// Collect guaranteed `col1 = col2` equalities from `Filter` and `Inner` `Join` nodes
/// below an `Aggregate`.
fn collect_guaranteed_col_equalities(plan: &LogicalPlan, out: &mut Vec<(Column, Column)>) {
    match plan {
        LogicalPlan::Filter(f) => {
            for c in split_conjuncts(&f.predicate) {
                if let Some((a, b)) = extract_col_col_eq(&c) {
                    if let (Some(ra), Some(rb)) = (resolve_column(plan, &a), resolve_column(plan, &b))
                    {
                        out.push((ra, rb));
                    }
                }
            }
            collect_guaranteed_col_equalities(&f.input, out);
        }
        LogicalPlan::Join(j) if j.join_type == JoinType::Inner => {
            for (l, r) in &j.on {
                if let (Expr::Column(lc), Expr::Column(rc)) = (l, r)
                    && let (Some(rl), Some(rr)) =
                        (resolve_column(plan, lc), resolve_column(plan, rc))
                {
                    out.push((rl, rr));
                }
            }
            if let Some(filter) = &j.filter {
                for c in split_conjuncts(filter) {
                    if let Some((a, b)) = extract_col_col_eq(&c)
                        && let (Some(ra), Some(rb)) =
                            (resolve_column(plan, &a), resolve_column(plan, &b))
                    {
                        out.push((ra, rb));
                    }
                }
            }
            collect_guaranteed_col_equalities(&j.left, out);
            collect_guaranteed_col_equalities(&j.right, out);
        }
        LogicalPlan::SubqueryAlias(sa) => {
            collect_guaranteed_col_equalities(&sa.input, out);
        }
        _ => {}
    }
}

/// Minimize `GROUP BY` keys using guaranteed column equalities (`CypherLean/Optimize/GroupByElim.lean`).
///
/// When an `Aggregate` groups by both `a.k` and `b.k` over an `Inner` equijoin `ON a.k = b.k`
/// (or a `Filter` enforcing `a.k = b.k`), `b.k` is functionally determined by `a.k`. Dropping
/// `b.k` from `group_expr` and projecting `a.k AS b.k` above the aggregate shrinks shuffle
/// and state keys without changing results.
#[derive(Debug, Default)]
pub struct MinimizeGroupByViaEqualities;

impl OptimizerRule for MinimizeGroupByViaEqualities {
    fn name(&self) -> &str {
        "arroyo_minimize_group_by_via_equalities"
    }

    fn apply_order(&self) -> Option<ApplyOrder> {
        Some(ApplyOrder::BottomUp)
    }

    fn supports_rewrite(&self) -> bool {
        true
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        _config: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        let LogicalPlan::Aggregate(agg) = plan else {
            return Ok(Transformed::no(plan));
        };
        if agg.group_expr.len() < 2 {
            return Ok(Transformed::no(LogicalPlan::Aggregate(agg)));
        }

        let mut eqs = Vec::new();
        collect_guaranteed_col_equalities(&agg.input, &mut eqs);
        if eqs.is_empty() {
            return Ok(Transformed::no(LogicalPlan::Aggregate(agg)));
        }

        let mut adj: HashMap<Column, Vec<Column>> = HashMap::new();
        for (a, b) in eqs {
            adj.entry(a.clone()).or_default().push(b.clone());
            adj.entry(b).or_default().push(a);
        }

        // For each group_expr index, check if it is a Column equated to an earlier group_expr Column.
        let mut kept_indices: Vec<usize> = Vec::new();
        let mut kept_cols: Vec<(usize, Column)> = Vec::new();
        // Maps dropped group_expr index -> index in `new_group_expr` of the representative column.
        let mut dropped_to_rep: HashMap<usize, usize> = HashMap::new();

        for (idx, expr) in agg.group_expr.iter().enumerate() {
            if let Expr::Column(c) = expr
                && let Some(resolved) = resolve_column(&agg.input, c)
            {
                // BFS to see if `resolved` reaches any already-kept group column.
                let mut visited = HashSet::new();
                let mut stack = vec![resolved.clone()];
                visited.insert(resolved.clone());
                let mut found_rep: Option<usize> = None;
                while let Some(curr) = stack.pop() {
                    if let Some((new_pos, _)) = kept_cols.iter().find(|(_, kc)| kc == &curr) {
                        found_rep = Some(*new_pos);
                        break;
                    }
                    if let Some(neighbors) = adj.get(&curr) {
                        for n in neighbors {
                            if visited.insert(n.clone()) {
                                stack.push(n.clone());
                            }
                        }
                    }
                }
                if let Some(rep_new_idx) = found_rep {
                    dropped_to_rep.insert(idx, rep_new_idx);
                    continue;
                }
                let new_pos = kept_indices.len();
                kept_indices.push(idx);
                kept_cols.push((new_pos, resolved));
            } else {
                kept_indices.push(idx);
            }
        }

        if dropped_to_rep.is_empty() {
            return Ok(Transformed::no(LogicalPlan::Aggregate(agg)));
        }

        let orig_schema = agg.schema.clone();
        let orig_group_len = agg.group_expr.len();
        let new_group_expr: Vec<Expr> = kept_indices
            .iter()
            .map(|&i| agg.group_expr[i].clone())
            .collect();
        let new_group_len = new_group_expr.len();

        let new_agg = LogicalPlan::Aggregate(Aggregate::try_new(
            agg.input.clone(),
            new_group_expr,
            agg.aggr_expr.clone(),
        )?);

        // Build a Projection that restores the exact original Aggregate output schema.
        let mut old_to_new_group: HashMap<usize, usize> = HashMap::new();
        for (new_pos, &old_idx) in kept_indices.iter().enumerate() {
            old_to_new_group.insert(old_idx, new_pos);
        }
        for (old_idx, rep_new_pos) in dropped_to_rep {
            old_to_new_group.insert(old_idx, rep_new_pos);
        }

        let mut proj_exprs = Vec::with_capacity(orig_schema.fields().len());
        for i in 0..orig_schema.fields().len() {
            let (orig_q, orig_f) = orig_schema.qualified_field(i);
            let new_idx = if i < orig_group_len {
                old_to_new_group[&i]
            } else {
                new_group_len + (i - orig_group_len)
            };
            let (new_q, new_f) = new_agg.schema().qualified_field(new_idx);
            let col_expr = Expr::Column(Column::new(new_q.cloned(), new_f.name()));
            let expr = if new_q == orig_q && new_f.name() == orig_f.name() {
                col_expr
            } else {
                col_expr.alias_qualified(orig_q.cloned(), orig_f.name())
            };
            proj_exprs.push(expr);
        }

        let projected = LogicalPlan::Projection(Projection::try_new_with_schema(
            proj_exprs,
            Arc::new(new_agg),
            orig_schema,
        )?);
        Ok(Transformed::yes(projected))
    }
}

/// Pre-aggregation pushdown before PK-unique `LookupJoin` (`CypherLean/Materialize/StreamStatOpt.lean`
/// `aggBeforePkLookup_eq`).
///
/// Rewrites a windowed `Aggregate` over an `Inner`/`Left` `LookupJoin` (whose aggregates are
/// algebraic `COUNT`/`SUM`/`MIN`/`MAX` over left-stream columns) into:
///   1. A pre-aggregation (`GROUP BY left_join_key, window, ...`) on the left stream *before*
///      the `LookupJoin`, collapsing duplicate lookup keys per window into a single external lookup.
///   2. The `LookupJoin` on the pre-aggregated stream.
///   3. A rollup `Aggregate` (`SUM` of `COUNT`/`SUM`, `MIN` of `MIN`, `MAX` of `MAX`) after the join.
#[derive(Debug)]
pub struct PushPreAggBelowLookupJoin {
    /// Lookup table names mapped to their primary key column names.
    lookup_pks: HashMap<UniCase<String>, HashSet<String>>,
}

impl PushPreAggBelowLookupJoin {
    pub fn new(schema_provider: &ArroyoSchemaProvider) -> Self {
        let mut lookup_pks = HashMap::new();
        for (name, table) in schema_provider.tables() {
            if let Table::LookupTable(ct) = table {
                lookup_pks.insert(
                    name.clone(),
                    ct.primary_keys.iter().cloned().collect(),
                );
            }
        }
        Self { lookup_pks }
    }

    fn find_lookup_table_pks(&self, plan: &LogicalPlan) -> Option<&HashSet<String>> {
        match plan {
            LogicalPlan::TableScan(ts) => {
                self.lookup_pks.get(&UniCase::new(ts.table_name.table().to_string()))
            }
            LogicalPlan::SubqueryAlias(sa) => self.find_lookup_table_pks(&sa.input),
            LogicalPlan::Filter(f) => self.find_lookup_table_pks(&f.input),
            _ => None,
        }
    }
}

fn is_window_tumble_or_hop(expr: &Expr) -> bool {
    match expr {
        Expr::Alias(a) => is_window_tumble_or_hop(&a.expr),
        Expr::ScalarFunction(sf) => matches!(sf.func.name(), "tumble" | "hop"),
        _ => false,
    }
}

#[derive(Clone, Copy)]
enum RollupKind {
    Sum,
    Min,
    Max,
}

fn classify_decomposable_agg(expr: &Expr, left_schema: &DFSchemaRef) -> Option<RollupKind> {
    let inner = match expr {
        Expr::Alias(a) => a.expr.as_ref(),
        other => other,
    };
    let Expr::AggregateFunction(af) = inner else {
        return None;
    };
    if af.params.distinct || af.params.filter.is_some() || !af.params.order_by.is_empty() {
        return None;
    }
    // Every column referenced in the aggregate arguments must belong to the left stream.
    for arg in &af.params.args {
        for col in arg.column_refs() {
            if left_schema.qualified_field_from_column(col).is_err() {
                return None;
            }
        }
    }
    match af.func.name().to_lowercase().as_str() {
        "count" | "sum" => Some(RollupKind::Sum),
        "min" => Some(RollupKind::Min),
        "max" => Some(RollupKind::Max),
        _ => None,
    }
}

impl OptimizerRule for PushPreAggBelowLookupJoin {
    fn name(&self) -> &str {
        "arroyo_push_pre_agg_below_lookup_join"
    }

    fn apply_order(&self) -> Option<ApplyOrder> {
        Some(ApplyOrder::BottomUp)
    }

    fn supports_rewrite(&self) -> bool {
        true
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        _config: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        if self.lookup_pks.is_empty() {
            return Ok(Transformed::no(plan));
        }

        let LogicalPlan::Aggregate(agg) = plan else {
            return Ok(Transformed::no(plan));
        };
        let LogicalPlan::Join(join) = agg.input.as_ref() else {
            return Ok(Transformed::no(LogicalPlan::Aggregate(agg)));
        };

        // Avoid re-applying if the left side is already pre-aggregated.
        if matches!(join.left.as_ref(), LogicalPlan::Aggregate(_)) {
            return Ok(Transformed::no(LogicalPlan::Aggregate(agg)));
        }

        // Only Inner or Left equijoin on LookupTable primary keys, with no extra join filter.
        if !matches!(join.join_type, JoinType::Inner | JoinType::Left)
            || join.filter.is_some()
            || join.on.is_empty()
        {
            return Ok(Transformed::no(LogicalPlan::Aggregate(agg)));
        }

        let Some(pks) = self.find_lookup_table_pks(&join.right) else {
            return Ok(Transformed::no(LogicalPlan::Aggregate(agg)));
        };
        if pks.is_empty() {
            return Ok(Transformed::no(LogicalPlan::Aggregate(agg)));
        }

        // Verify every right-side equijoin expression is a PK column of the lookup table
        // and every left-side equijoin expression is a simple column from join.left.
        let mut left_key_cols: Vec<Column> = Vec::new();
        for (l_expr, r_expr) in &join.on {
            let (Expr::Column(lc), Expr::Column(rc)) = (l_expr, r_expr) else {
                return Ok(Transformed::no(LogicalPlan::Aggregate(agg)));
            };
            if !pks.contains(&rc.name) {
                return Ok(Transformed::no(LogicalPlan::Aggregate(agg)));
            }
            if join.left.schema().qualified_field_from_column(lc).is_err() {
                return Ok(Transformed::no(LogicalPlan::Aggregate(agg)));
            }
            left_key_cols.push(lc.clone());
        }

        // Require a tumbling or hopping window in group_expr (nested updating aggregates
        // are not supported by Arroyo).
        let window_indices: Vec<usize> = agg
            .group_expr
            .iter()
            .enumerate()
            .filter_map(|(i, e)| is_window_tumble_or_hop(e).then_some(i))
            .collect();
        if window_indices.len() != 1 {
            return Ok(Transformed::no(LogicalPlan::Aggregate(agg)));
        }
        let window_idx = window_indices[0];
        let window_expr = agg.group_expr[window_idx].clone();

        // Check all aggr_exprs are decomposable aggregates over left-stream columns only.
        if agg.aggr_expr.is_empty() {
            return Ok(Transformed::no(LogicalPlan::Aggregate(agg)));
        }
        let mut rollup_kinds = Vec::with_capacity(agg.aggr_expr.len());
        for ae in &agg.aggr_expr {
            let Some(kind) = classify_decomposable_agg(ae, join.left.schema()) else {
                return Ok(Transformed::no(LogicalPlan::Aggregate(agg)));
            };
            rollup_kinds.push(kind);
        }

        // Every non-window group_expr must reference either only left columns or only right columns.
        let mut extra_left_cols: Vec<Column> = Vec::new();
        for (i, ge) in agg.group_expr.iter().enumerate() {
            if i == window_idx {
                continue;
            }
            let refs = ge.column_refs();
            let all_left = refs
                .iter()
                .all(|c| join.left.schema().qualified_field_from_column(c).is_ok());
            let all_right = refs
                .iter()
                .all(|c| join.right.schema().qualified_field_from_column(c).is_ok());
            if !all_left && !all_right {
                return Ok(Transformed::no(LogicalPlan::Aggregate(agg)));
            }
            if all_left {
                for c in refs {
                    if !left_key_cols.contains(c) && !extra_left_cols.contains(c) {
                        extra_left_cols.push(c.clone());
                    }
                }
            }
        }

        // Build pre-aggregation on join.left:
        // group_expr = [left_key_cols..., extra_left_cols..., window_expr]
        let mut pre_group_expr: Vec<Expr> = Vec::new();
        for c in &left_key_cols {
            let e = Expr::Column(c.clone());
            if !pre_group_expr.contains(&e) {
                pre_group_expr.push(e);
            }
        }
        for c in &extra_left_cols {
            let e = Expr::Column(c.clone());
            if !pre_group_expr.contains(&e) {
                pre_group_expr.push(e);
            }
        }
        pre_group_expr.push(window_expr);

        let pre_agg_expr: Vec<Expr> = agg
            .aggr_expr
            .iter()
            .enumerate()
            .map(|(i, e)| e.clone().unalias().alias(format!("__pre_agg_{i}")))
            .collect();

        let pre_agg = LogicalPlan::Aggregate(Aggregate::try_new(
            join.left.clone(),
            pre_group_expr,
            pre_agg_expr,
        )?);

        // Rebuild the LookupJoin with `pre_agg` as the left input.
        let new_join = LogicalPlan::Join(Join::try_new(
            Arc::new(pre_agg),
            join.right.clone(),
            join.on.clone(),
            None,
            join.join_type,
            join.join_constraint,
            join.null_equality,
            join.null_aware,
        )?);

        // Build rollup aggregates over the `__pre_agg_i` columns.
        let rollup_aggr_expr: Vec<Expr> = agg
            .aggr_expr
            .iter()
            .zip(rollup_kinds.iter())
            .enumerate()
            .map(|(i, (orig_expr, kind))| {
                let pre_col = Expr::Column(Column::new_unqualified(format!("__pre_agg_{i}")));
                let rolled = match kind {
                    RollupKind::Sum => sum(pre_col),
                    RollupKind::Min => min(pre_col),
                    RollupKind::Max => max(pre_col),
                };
                let orig_name = orig_expr
                    .name_for_alias()
                    .unwrap_or_else(|_| format!("__agg_{i}"));
                rolled.alias(orig_name)
            })
            .collect();

        let new_agg = LogicalPlan::Aggregate(Aggregate::try_new(
            Arc::new(new_join),
            agg.group_expr.clone(),
            rollup_aggr_expr,
        )?);

        // If the schema names/qualifiers differ from the original Aggregate, restore them.
        if new_agg.schema() == &agg.schema {
            Ok(Transformed::yes(new_agg))
        } else {
            let proj_exprs: Vec<Expr> = new_agg
                .schema()
                .iter()
                .zip(agg.schema.iter())
                .map(|((nq, nf), (oq, of))| {
                    let c = Expr::Column(Column::new(nq.cloned(), nf.name()));
                    if nq == oq && nf.name() == of.name() {
                        c
                    } else {
                        c.alias_qualified(oq.cloned(), of.name())
                    }
                })
                .collect();
            let projected = LogicalPlan::Projection(Projection::try_new_with_schema(
                proj_exprs,
                Arc::new(new_agg),
                agg.schema.clone(),
            )?);
            Ok(Transformed::yes(projected))
        }
    }
}

fn scalar_as_non_neg_usize(sv: &ScalarValue) -> Option<usize> {
    match sv {
        ScalarValue::Int8(Some(v)) if *v >= 0 => Some(*v as usize),
        ScalarValue::Int16(Some(v)) if *v >= 0 => Some(*v as usize),
        ScalarValue::Int32(Some(v)) if *v >= 0 => Some(*v as usize),
        ScalarValue::Int64(Some(v)) if *v >= 0 => Some(*v as usize),
        ScalarValue::UInt8(Some(v)) => Some(*v as usize),
        ScalarValue::UInt16(Some(v)) => Some(*v as usize),
        ScalarValue::UInt32(Some(v)) => Some(*v as usize),
        ScalarValue::UInt64(Some(v)) => usize::try_from(*v).ok(),
        _ => None,
    }
}

/// Extract an upper bound `fetch` on a `ROW_NUMBER()` column `target_col` from a `Filter`
/// predicate (`target_col <= k`, `target_col < k`, `target_col = k`, or reversed).
fn extract_row_number_upper_bound(predicate: &Expr, target_col: &Column) -> Option<usize> {
    let mut best: Option<usize> = None;
    for conjunct in split_conjuncts(predicate) {
        let Expr::BinaryExpr(BinaryExpr { left, op, right }) = conjunct else {
            continue;
        };
        let bound = match (left.as_ref(), op, right.as_ref()) {
            (Expr::Column(c), Operator::LtEq | Operator::Eq, Expr::Literal(sv, _))
                if c.name == target_col.name =>
            {
                scalar_as_non_neg_usize(sv)
            }
            (Expr::Column(c), Operator::Lt, Expr::Literal(sv, _)) if c.name == target_col.name => {
                scalar_as_non_neg_usize(sv).map(|v| v.saturating_sub(1))
            }
            (Expr::Literal(sv, _), Operator::GtEq | Operator::Eq, Expr::Column(c))
                if c.name == target_col.name =>
            {
                scalar_as_non_neg_usize(sv)
            }
            (Expr::Literal(sv, _), Operator::Gt, Expr::Column(c)) if c.name == target_col.name => {
                scalar_as_non_neg_usize(sv).map(|v| v.saturating_sub(1))
            }
            _ => None,
        };
        if let Some(b) = bound {
            best = Some(best.map_or(b, |prev| prev.min(b)));
        }
    }
    best
}

fn is_row_number_window(window: &Window) -> Option<Column> {
    if window.window_expr.len() != 1 {
        return None;
    }
    let expr = window.window_expr[0].clone().unalias();
    let Expr::WindowFunction(wf) = expr else {
        return None;
    };
    let is_row_num = match &wf.fun {
        WindowFunctionDefinition::WindowUDF(udf) => udf.name().eq_ignore_ascii_case("row_number"),
        _ => false,
    };
    if !is_row_num {
        return None;
    }
    // Window's output schema appends the window_expr column at the end.
    let (q, f) = window
        .schema
        .qualified_field(window.schema.fields().len() - 1);
    Some(Column::new(q.cloned(), f.name()))
}

/// Trace a `WindowFunctionExtension` beneath optional `Projection` / `SubqueryAlias` layers,
/// mapping the `ROW_NUMBER()` column name upward to the filter's schema.
fn find_window_ext_and_col(
    plan: &LogicalPlan,
) -> Option<(Column, &crate::extension::window_fn::WindowFunctionExtension)> {
    match plan {
        LogicalPlan::Extension(Extension { node }) => {
            let ext = node
                .as_any()
                .downcast_ref::<crate::extension::window_fn::WindowFunctionExtension>()?;
            if !ext.key_fields.is_empty() {
                // Only valid when partitioned solely by the window (1 partition per window bin).
                return None;
            }
            let LogicalPlan::Window(win) = &ext.window_plan else {
                return None;
            };
            let col = is_row_number_window(win)?;
            Some((col, ext))
        }
        LogicalPlan::SubqueryAlias(sa) => {
            let (col, ext) = find_window_ext_and_col(&sa.input)?;
            let idx = sa.input.schema().index_of_column(&col).ok()?;
            let (q, f) = sa.schema.qualified_field(idx);
            Some((Column::new(q.cloned(), f.name()), ext))
        }
        LogicalPlan::Projection(proj) => {
            let (col, ext) = find_window_ext_and_col(&proj.input)?;
            for (i, expr) in proj.expr.iter().enumerate() {
                if let Expr::Column(c) = expr.clone().unalias()
                    && c.name == col.name
                {
                    let (q, f) = proj.schema.qualified_field(i);
                    return Some((Column::new(q.cloned(), f.name()), ext));
                }
            }
            None
        }
        _ => None,
    }
}

fn set_window_ext_fetch(plan: LogicalPlan, fetch: usize) -> Result<Transformed<LogicalPlan>> {
    match plan {
        LogicalPlan::Extension(Extension { node }) => {
            if let Some(ext) = node
                .as_any()
                .downcast_ref::<crate::extension::window_fn::WindowFunctionExtension>()
                && let LogicalPlan::Window(win) = &ext.window_plan
                && let LogicalPlan::Sort(sort) = win.input.as_ref()
            {
                let new_fetch = Some(sort.fetch.map_or(fetch, |prev| prev.min(fetch)));
                if new_fetch == sort.fetch {
                    return Ok(Transformed::no(LogicalPlan::Extension(Extension { node })));
                }
                let new_sort = LogicalPlan::Sort(Sort {
                    expr: sort.expr.clone(),
                    input: sort.input.clone(),
                    fetch: new_fetch,
                });
                let new_win = LogicalPlan::Window(Window::try_new(
                    win.window_expr.clone(),
                    Arc::new(new_sort),
                )?);
                let new_ext = crate::extension::window_fn::WindowFunctionExtension::new(
                    new_win,
                    ext.key_fields.clone(),
                );
                return Ok(Transformed::yes(LogicalPlan::Extension(Extension {
                    node: Arc::new(new_ext),
                })));
            }
            Ok(Transformed::no(LogicalPlan::Extension(Extension { node })))
        }
        LogicalPlan::SubqueryAlias(sa) => {
            let inner = set_window_ext_fetch(Arc::unwrap_or_clone(sa.input), fetch)?;
            if inner.transformed {
                Ok(Transformed::yes(LogicalPlan::SubqueryAlias(
                    datafusion::logical_expr::SubqueryAlias::try_new(
                        Arc::new(inner.data),
                        sa.alias,
                    )?,
                )))
            } else {
                Ok(Transformed::no(LogicalPlan::SubqueryAlias(
                    datafusion::logical_expr::SubqueryAlias::try_new(
                        Arc::new(inner.data),
                        sa.alias,
                    )?,
                )))
            }
        }
        LogicalPlan::Projection(proj) => {
            let inner = set_window_ext_fetch(Arc::unwrap_or_clone(proj.input), fetch)?;
            if inner.transformed {
                Ok(Transformed::yes(LogicalPlan::Projection(
                    Projection::try_new_with_schema(proj.expr, Arc::new(inner.data), proj.schema)?,
                )))
            } else {
                Ok(Transformed::no(LogicalPlan::Projection(
                    Projection::try_new_with_schema(proj.expr, Arc::new(inner.data), proj.schema)?,
                )))
            }
        }
        other => Ok(Transformed::no(other)),
    }
}

/// Push `ROW_NUMBER() <= N` bounds into the `Sort` inside `WindowFunctionExtension`
/// (`CypherLean/Optimize/WinFrameTopN.lean`).
///
/// When a window function is partitioned solely by the streaming window (`key_fields.is_empty()`),
/// each window bin is a single partition, so setting `Sort.fetch = Some(N)` lets DataFusion use
/// a bounded `O(M log N)` Top-K sort instead of sorting all rows in the window.
pub(crate) fn push_window_top_n_fetch(plan: LogicalPlan) -> Result<LogicalPlan> {
    let res = plan.transform_up(|node| {
        let LogicalPlan::Filter(filter) = node else {
            return Ok(Transformed::no(node));
        };
        let Some((row_num_col, _)) = find_window_ext_and_col(&filter.input) else {
            return Ok(Transformed::no(LogicalPlan::Filter(filter)));
        };
        let Some(fetch) = extract_row_number_upper_bound(&filter.predicate, &row_num_col) else {
            return Ok(Transformed::no(LogicalPlan::Filter(filter)));
        };
        let updated = set_window_ext_fetch(Arc::unwrap_or_clone(filter.input), fetch)?;
        if updated.transformed {
            Ok(Transformed::yes(LogicalPlan::Filter(Filter::try_new(
                filter.predicate,
                Arc::new(updated.data),
            )?)))
        } else {
            Ok(Transformed::no(LogicalPlan::Filter(Filter::try_new(
                filter.predicate,
                Arc::new(updated.data),
            )?)))
        }
    })?;
    Ok(res.data)
}

/// Intra-SELECT aggregate simplification & deduplication (`CypherLean/Optimize/AggSimplify.lean`
/// and `AggRewrite.lean` `aggReuseWithinSelect_sound`).
///
/// 1. Rewrites `COUNT(non_null_expr)` (without DISTINCT/FILTER) to `COUNT(1)`, eliminating
///    per-row null checks and allowing `StreamingOptimizeProjections` to prune the column.
/// 2. Deduplicates structurally identical aggregate expressions within the same `Aggregate`
///    (e.g. `COUNT(*)` + `COUNT(non_null_col)` after step 1, or repeated `SUM(x)`), computing
///    each distinct accumulator once and projecting aliases above the `Aggregate`.
#[derive(Debug, Default)]
pub struct SimplifyAndDeduplicateAggregates;

fn simplify_count_non_null(expr: &Expr, input_schema: &DFSchemaRef) -> Option<Expr> {
    let (inner, alias_info) = match expr {
        Expr::Alias(a) => (a.expr.as_ref(), Some((a.relation.clone(), a.name.clone()))),
        other => (other, None),
    };
    let Expr::AggregateFunction(af) = inner else {
        return None;
    };
    if !af.func.name().eq_ignore_ascii_case("count")
        || af.params.distinct
        || af.params.filter.is_some()
        || !af.params.order_by.is_empty()
        || af.params.args.len() != 1
    {
        return None;
    }
    let arg = &af.params.args[0];
    // Already COUNT(1) / literal.
    if matches!(arg, Expr::Literal(_, _)) {
        return None;
    }
    if !matches!(arg, Expr::Column(_)) {
        return None;
    }
    if arg.nullable(input_schema).ok() != Some(false) {
        return None;
    }
    let mut new_af = af.clone();
    new_af.params.args = vec![lit(1i64)];
    let new_expr = Expr::AggregateFunction(new_af);
    Some(match alias_info {
        Some((rel, name)) => new_expr.alias_qualified(rel, name),
        None => new_expr,
    })
}

impl OptimizerRule for SimplifyAndDeduplicateAggregates {
    fn name(&self) -> &str {
        "arroyo_simplify_and_deduplicate_aggregates"
    }

    fn apply_order(&self) -> Option<ApplyOrder> {
        Some(ApplyOrder::BottomUp)
    }

    fn supports_rewrite(&self) -> bool {
        true
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        _config: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        let LogicalPlan::Aggregate(agg) = plan else {
            return Ok(Transformed::no(plan));
        };
        if agg.aggr_expr.is_empty() {
            return Ok(Transformed::no(LogicalPlan::Aggregate(agg)));
        }

        let input_schema = agg.input.schema();
        let mut changed = false;
        let simplified: Vec<Expr> = agg
            .aggr_expr
            .iter()
            .map(|e| {
                if let Some(s) = simplify_count_non_null(e, input_schema) {
                    changed = true;
                    s
                } else {
                    e.clone()
                }
            })
            .collect();

        // Deduplicate structurally identical aggregate expressions (ignoring outer alias).
        let mut unique_aggs: Vec<Expr> = Vec::with_capacity(simplified.len());
        let mut canonical_keys: Vec<Expr> = Vec::with_capacity(simplified.len());
        let mut old_to_unique: Vec<usize> = Vec::with_capacity(simplified.len());

        for expr in &simplified {
            let key = expr.clone().unalias();
            if let Some(pos) = canonical_keys.iter().position(|k| k == &key) {
                old_to_unique.push(pos);
                changed = true;
            } else {
                let pos = unique_aggs.len();
                canonical_keys.push(key);
                unique_aggs.push(expr.clone());
                old_to_unique.push(pos);
            }
        }

        if !changed {
            return Ok(Transformed::no(LogicalPlan::Aggregate(agg)));
        }

        let orig_schema = agg.schema.clone();
        let group_len = agg.group_expr.len();
        let new_agg = LogicalPlan::Aggregate(Aggregate::try_new(
            agg.input.clone(),
            agg.group_expr.clone(),
            unique_aggs,
        )?);

        // Restore the exact original output schema (preserving column names/aliases).
        if new_agg.schema() == &orig_schema {
            return Ok(Transformed::yes(new_agg));
        }

        let mut proj_exprs = Vec::with_capacity(orig_schema.fields().len());
        for i in 0..orig_schema.fields().len() {
            let (orig_q, orig_f) = orig_schema.qualified_field(i);
            let new_idx = if i < group_len {
                i
            } else {
                group_len + old_to_unique[i - group_len]
            };
            let (new_q, new_f) = new_agg.schema().qualified_field(new_idx);
            let col_expr = Expr::Column(Column::new(new_q.cloned(), new_f.name()));
            let expr = if new_q == orig_q && new_f.name() == orig_f.name() {
                col_expr
            } else {
                col_expr.alias_qualified(orig_q.cloned(), orig_f.name())
            };
            proj_exprs.push(expr);
        }

        let projected = LogicalPlan::Projection(Projection::try_new_with_schema(
            proj_exprs,
            Arc::new(new_agg),
            orig_schema,
        )?);
        Ok(Transformed::yes(projected))
    }
}

/// Multi-way streaming join reordering and outer-join right-side filter pushdown
/// (`CypherLean/Optimize/JoinOrder.lean`, `LeftJoinPushdown.lean`, `StreamStatOpt.lean`
/// `threeWayJoin_assoc_eq`).
///
/// 1. For `LEFT JOIN` (`RIGHT JOIN`) with non-equi `join.filter` conjuncts referencing only
///    the right (left) input, pushes those conjuncts into a `Filter` on the right (left) input
///    before buffering join state.
/// 2. For a left-deep 3-way `Inner` equijoin `(A ⋈ B) ⋈ C` where `C` is filtered, `B` is
///    unfiltered, `C` joins solely against `A`, and neither `B` nor `C` is a lookup table,
///    reorders to `(A ⋈ C) ⋈ B` (preserving output column order via `Projection`) to shrink
///    intermediate streaming join state.
#[derive(Debug)]
pub struct OptimizeStreamingJoins {
    lookup_tables: HashSet<UniCase<String>>,
}

impl OptimizeStreamingJoins {
    pub fn new(schema_provider: &ArroyoSchemaProvider) -> Self {
        let lookup_tables = schema_provider
            .tables()
            .iter()
            .filter_map(|(name, t)| matches!(t, Table::LookupTable(_)).then(|| name.clone()))
            .collect();
        Self { lookup_tables }
    }

    fn has_lookup(&self, plan: &LogicalPlan) -> bool {
        if self.lookup_tables.is_empty() {
            return false;
        }
        plan.exists(|p| {
            Ok(matches!(
                p,
                LogicalPlan::TableScan(ts)
                    if self.lookup_tables.contains(&UniCase::new(ts.table_name.table().to_string()))
            ))
        })
        .unwrap_or(false)
    }
}

fn plan_has_filter(plan: &LogicalPlan) -> bool {
    plan.exists(|p| Ok(matches!(p, LogicalPlan::Filter(_))))
        .unwrap_or(false)
}

fn expr_uses_only_schema(expr: &Expr, schema: &DFSchemaRef) -> bool {
    let refs = expr.column_refs();
    !refs.is_empty()
        && refs
            .iter()
            .all(|c| schema.qualified_field_from_column(c).is_ok())
}

impl OptimizerRule for OptimizeStreamingJoins {
    fn name(&self) -> &str {
        "arroyo_optimize_streaming_joins"
    }

    fn apply_order(&self) -> Option<ApplyOrder> {
        Some(ApplyOrder::BottomUp)
    }

    fn supports_rewrite(&self) -> bool {
        true
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        _config: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        let LogicalPlan::Join(mut join) = plan else {
            return Ok(Transformed::no(plan));
        };

        // 1. LeftJoinPushdown / RightJoinPushdown on join.filter conjuncts.
        if let Some(filter_expr) = join.filter.clone()
            && matches!(join.join_type, JoinType::Left | JoinType::Right)
            && !self.has_lookup(&join.right)
        {
            let target_is_right = join.join_type == JoinType::Left;
            let target_schema = if target_is_right {
                join.right.schema()
            } else {
                join.left.schema()
            };
            let mut pushed = Vec::new();
            let mut kept = Vec::new();
            for c in split_conjuncts(&filter_expr) {
                if is_pure_pushable_expr(&c) && expr_uses_only_schema(&c, target_schema) {
                    pushed.push(c);
                } else {
                    kept.push(c);
                }
            }
            if !pushed.is_empty() {
                let pushed_pred = combine_conjuncts(pushed).expect("non-empty pushed");
                if target_is_right {
                    join.right = Arc::new(LogicalPlan::Filter(Filter::try_new(
                        pushed_pred,
                        join.right,
                    )?));
                } else {
                    join.left = Arc::new(LogicalPlan::Filter(Filter::try_new(
                        pushed_pred,
                        join.left,
                    )?));
                }
                join.filter = combine_conjuncts(kept);
                return Ok(Transformed::yes(LogicalPlan::Join(join)));
            }
        }

        // 2. Filtered-first 3-way Inner equijoin reordering: (A ⋈ B) ⋈ C -> (A ⋈ C) ⋈ B
        if join.join_type == JoinType::Inner
            && join.filter.is_none()
            && !join.on.is_empty()
            && !self.has_lookup(&join.right)
            && plan_has_filter(&join.right)
            && let LogicalPlan::Join(inner) = join.left.as_ref()
            && inner.join_type == JoinType::Inner
            && inner.filter.is_none()
            && !inner.on.is_empty()
            && !self.has_lookup(&inner.right)
            && !plan_has_filter(&inner.right)
        {
            let a = &inner.left;
            let b = &inner.right;
            let c = &join.right;

            // Every left-side equijoin expression in outer.on must reference only A's columns.
            let outer_joins_only_a = join.on.iter().all(|(l_expr, _)| {
                let refs = l_expr.column_refs();
                !refs.is_empty()
                    && refs
                        .iter()
                        .all(|col| a.schema().qualified_field_from_column(col).is_ok())
            });

            if outer_joins_only_a {
                let orig_schema = join.schema.clone();
                let a_join_c = LogicalPlan::Join(Join::try_new(
                    a.clone(),
                    c.clone(),
                    join.on.clone(),
                    None,
                    JoinType::Inner,
                    join.join_constraint,
                    join.null_equality,
                    join.null_aware,
                )?);
                let reordered = LogicalPlan::Join(Join::try_new(
                    Arc::new(a_join_c),
                    b.clone(),
                    inner.on.clone(),
                    None,
                    JoinType::Inner,
                    inner.join_constraint,
                    inner.null_equality,
                    inner.null_aware,
                )?);

                // Restore original column order (A, B, C) via Projection.
                let proj_exprs: Vec<Expr> = orig_schema
                    .iter()
                    .map(|(q, f)| Expr::Column(Column::new(q.cloned(), f.name())))
                    .collect();
                let projected = LogicalPlan::Projection(Projection::try_new_with_schema(
                    proj_exprs,
                    Arc::new(reordered),
                    orig_schema,
                )?);
                return Ok(Transformed::yes(projected));
            }
        }

        Ok(Transformed::no(LogicalPlan::Join(join)))
    }
}

/// Windowed `COUNT(DISTINCT x)` two-stage splitting (`CypherLean/Optimize/AggTwoPhase.lean`
/// `aggDistinctSplit_sound`, `StreamSkewSalting.lean` `saltedCountDistinct_sound`).
///
/// DataFusion's `SingleDistinctToGroupBy` is disabled in Arroyo because non-windowed
/// updating aggregates cannot be nested. For tumbling/hopping windowed aggregates, Arroyo
/// supports nested windowed aggregates (`WindowBehavior::InData`), so splitting a single
/// `COUNT(DISTINCT x)` into:
///   Stage 1: `GROUP BY group_keys..., window, x` (parallel deduplication across all subtasks)
///   Stage 2: `GROUP BY group_keys..., window` computing `COUNT(x)`
/// parallelizes distinct-set maintenance across subtasks and eliminates hot-key stragglers.
#[derive(Debug, Default)]
pub struct SplitWindowedCountDistinct;

impl OptimizerRule for SplitWindowedCountDistinct {
    fn name(&self) -> &str {
        "arroyo_split_windowed_count_distinct"
    }

    fn apply_order(&self) -> Option<ApplyOrder> {
        Some(ApplyOrder::BottomUp)
    }

    fn supports_rewrite(&self) -> bool {
        true
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        _config: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        let LogicalPlan::Aggregate(agg) = plan else {
            return Ok(Transformed::no(plan));
        };

        // Must have exactly one tumbling/hopping window expression in group_expr.
        let window_indices: Vec<usize> = agg
            .group_expr
            .iter()
            .enumerate()
            .filter_map(|(i, e)| is_window_tumble_or_hop(e).then_some(i))
            .collect();
        if window_indices.len() != 1 {
            return Ok(Transformed::no(LogicalPlan::Aggregate(agg)));
        }

        // Must have exactly one aggregate expression: `COUNT(DISTINCT x)` without FILTER/ORDER BY.
        if agg.aggr_expr.len() != 1 {
            return Ok(Transformed::no(LogicalPlan::Aggregate(agg)));
        }
        let orig_agg_expr = &agg.aggr_expr[0];
        let inner = match orig_agg_expr {
            Expr::Alias(a) => a.expr.as_ref(),
            other => other,
        };
        let Expr::AggregateFunction(af) = inner else {
            return Ok(Transformed::no(LogicalPlan::Aggregate(agg)));
        };
        if !af.func.name().eq_ignore_ascii_case("count")
            || !af.params.distinct
            || af.params.filter.is_some()
            || !af.params.order_by.is_empty()
            || af.params.args.len() != 1
        {
            return Ok(Transformed::no(LogicalPlan::Aggregate(agg)));
        }
        let distinct_arg = af.params.args[0].clone();
        if agg.group_expr.contains(&distinct_arg) {
            return Ok(Transformed::no(LogicalPlan::Aggregate(agg)));
        }

        // Stage 1: GROUP BY orig_group_expr..., distinct_arg AS __distinct_val
        let mut stage1_group_expr = agg.group_expr.clone();
        stage1_group_expr.push(distinct_arg.alias("__distinct_val"));
        let stage1 = LogicalPlan::Aggregate(Aggregate::try_new(
            agg.input.clone(),
            stage1_group_expr,
            vec![],
        )?);

        // Stage 2: GROUP BY stage1's original group cols (including the window col), COUNT(__distinct_val)
        let orig_group_len = agg.group_expr.len();
        let stage2_group_expr: Vec<Expr> = (0..orig_group_len)
            .map(|i| {
                let (q, f) = stage1.schema().qualified_field(i);
                Expr::Column(Column::new(q.cloned(), f.name()))
            })
            .collect();
        let (dq, df) = stage1.schema().qualified_field(orig_group_len);
        let distinct_col = Expr::Column(Column::new(dq.cloned(), df.name()));
        let orig_agg_name = orig_agg_expr
            .name_for_alias()
            .unwrap_or_else(|_| "count".to_string());
        let stage2_agg_expr = vec![count(distinct_col).alias(orig_agg_name)];

        let stage2 = LogicalPlan::Aggregate(Aggregate::try_new(
            Arc::new(stage1),
            stage2_group_expr,
            stage2_agg_expr,
        )?);

        if stage2.schema() == &agg.schema {
            Ok(Transformed::yes(stage2))
        } else {
            let proj_exprs: Vec<Expr> = stage2
                .schema()
                .iter()
                .zip(agg.schema.iter())
                .map(|((nq, nf), (oq, of))| {
                    let c = Expr::Column(Column::new(nq.cloned(), nf.name()));
                    if nq == oq && nf.name() == of.name() {
                        c
                    } else {
                        c.alias_qualified(oq.cloned(), of.name())
                    }
                })
                .collect();
            let projected = LogicalPlan::Projection(Projection::try_new_with_schema(
                proj_exprs,
                Arc::new(stage2),
                agg.schema.clone(),
            )?);
            Ok(Transformed::yes(projected))
        }
    }
}

/// Extract a top-level windowed `Aggregate` (optionally beneath a single `Projection`).
fn extract_top_window_agg(plan: &LogicalPlan) -> Option<(Option<&Projection>, &Aggregate)> {
    let (proj, agg) = match plan {
        LogicalPlan::Aggregate(a) => (None, a),
        LogicalPlan::Projection(p) => match p.input.as_ref() {
            LogicalPlan::Aggregate(a) => (Some(p), a),
            _ => return None,
        },
        _ => return None,
    };
    if agg.group_expr.iter().any(is_window_tumble_or_hop) && !agg.aggr_expr.is_empty() {
        Some((proj, agg))
    } else {
        None
    }
}

/// Check if two `Aggregate` inputs are identical or are `TableScan`s of the same table
/// with identical filters/fetch, returning their merged input (unioning scan projections).
fn merge_compatible_agg_inputs(a: &LogicalPlan, b: &LogicalPlan) -> Result<Option<LogicalPlan>> {
    if a == b {
        return Ok(Some(a.clone()));
    }
    if let (LogicalPlan::TableScan(ta), LogicalPlan::TableScan(tb)) = (a, b)
        && ta.table_name == tb.table_name
        && ta.filters == tb.filters
        && ta.fetch == tb.fetch
    {
        let merged_proj = match (&ta.projection, &tb.projection) {
            (Some(pa), Some(pb)) => {
                let mut set: BTreeSet<usize> = pa.iter().copied().collect();
                set.extend(pb.iter().copied());
                Some(set.into_iter().collect())
            }
            _ => None,
        };
        let merged = LogicalPlan::TableScan(datafusion::logical_expr::TableScan::try_new(
            ta.table_name.clone(),
            ta.source.clone(),
            merged_proj,
            ta.filters.clone(),
            ta.fetch,
        )?);
        return Ok(Some(merged));
    }
    Ok(None)
}

/// Multi-sink Window TVF fusion (`CypherLean/Materialize/StreamOpt.lean` `fuseWindowTvfs_sound`).
///
/// When multiple `INSERT INTO` queries compute *different* aggregates over the same
/// `(source, group_expr)` (including matching `tumble`/`hop` window), fuses them into a single
/// shared `Aggregate` computing the union of `aggr_expr`s, with thin per-sink `Projection`s.
/// Downstream `CommonSubplanOptimizer` then merges the identical stateful window operators
/// into a single operator feeding all sinks.
pub(crate) fn fuse_multi_sink_window_aggregates(plans: &mut [LogicalPlan]) -> Result<()> {
    if plans.len() < 2 {
        return Ok(());
    }

    // Group plan indices that share compatible inputs and identical group_expr.
    let mut visited = vec![false; plans.len()];
    let mut groups: Vec<(LogicalPlan, Vec<usize>)> = Vec::new();

    for i in 0..plans.len() {
        if visited[i] {
            continue;
        }
        let Some((_, agg_i)) = extract_top_window_agg(&plans[i]) else {
            continue;
        };
        let mut merged_input = agg_i.input.as_ref().clone();
        let mut members = vec![i];
        visited[i] = true;

        for j in (i + 1)..plans.len() {
            if visited[j] {
                continue;
            }
            let Some((_, agg_j)) = extract_top_window_agg(&plans[j]) else {
                continue;
            };
            if agg_i.group_expr != agg_j.group_expr {
                continue;
            }
            if let Some(new_merged) = merge_compatible_agg_inputs(&merged_input, &agg_j.input)? {
                merged_input = new_merged;
                members.push(j);
                visited[j] = true;
            }
        }

        if members.len() >= 2 {
            groups.push((merged_input, members));
        }
    }

    for (merged_input, members) in groups {
        // Collect the union of all aggr_exprs across the group (deduplicated by unaliased expr).
        let group_expr = extract_top_window_agg(&plans[members[0]])
            .unwrap()
            .1
            .group_expr
            .clone();
        let group_len = group_expr.len();

        let mut combined_aggs: Vec<Expr> = Vec::new();
        let mut canonical_keys: Vec<Expr> = Vec::new();
        let mut member_agg_maps: Vec<Vec<usize>> = Vec::with_capacity(members.len());

        for &idx in &members {
            let (_, agg) = extract_top_window_agg(&plans[idx]).unwrap();
            let mut mapping = Vec::with_capacity(agg.aggr_expr.len());
            for ae in &agg.aggr_expr {
                let key = ae.clone().unalias();
                if let Some(pos) = canonical_keys.iter().position(|k| k == &key) {
                    mapping.push(pos);
                } else {
                    let pos = combined_aggs.len();
                    canonical_keys.push(key.clone());
                    combined_aggs.push(key.alias(format!("__fused_agg_{pos}")));
                    mapping.push(pos);
                }
            }
            member_agg_maps.push(mapping);
        }

        // Only fuse when the combined aggregate actually adds shared expressions.
        if members.iter().all(|&idx| {
            extract_top_window_agg(&plans[idx])
                .unwrap()
                .1
                .aggr_expr
                .len()
                == combined_aggs.len()
        }) && combined_aggs.len() == extract_top_window_agg(&plans[members[0]]).unwrap().1.aggr_expr.len()
        {
            // Already identical aggr_exprs — CommonSubplanOptimizer handles this directly.
            continue;
        }

        let fused_agg = Arc::new(LogicalPlan::Aggregate(Aggregate::try_new(
            Arc::new(merged_input),
            group_expr,
            combined_aggs,
        )?));

        for (&idx, agg_map) in members.iter().zip(member_agg_maps.iter()) {
            let (outer_proj, orig_agg) = extract_top_window_agg(&plans[idx]).unwrap();
            let orig_agg_schema = orig_agg.schema.clone();
            let outer_proj_owned = outer_proj.cloned();

            // Project fused_agg down to orig_agg's exact schema.
            let mut narrow_exprs = Vec::with_capacity(orig_agg_schema.fields().len());
            for col_i in 0..orig_agg_schema.fields().len() {
                let (oq, of) = orig_agg_schema.qualified_field(col_i);
                let fused_idx = if col_i < group_len {
                    col_i
                } else {
                    group_len + agg_map[col_i - group_len]
                };
                let (fq, ff) = fused_agg.schema().qualified_field(fused_idx);
                let col_expr = Expr::Column(Column::new(fq.cloned(), ff.name()));
                let expr = if fq == oq && ff.name() == of.name() {
                    col_expr
                } else {
                    col_expr.alias_qualified(oq.cloned(), of.name())
                };
                narrow_exprs.push(expr);
            }

            let narrowed = LogicalPlan::Projection(Projection::try_new_with_schema(
                narrow_exprs,
                fused_agg.clone(),
                orig_agg_schema,
            )?);

            plans[idx] = if let Some(proj) = outer_proj_owned {
                LogicalPlan::Projection(Projection::try_new_with_schema(
                    proj.expr,
                    Arc::new(narrowed),
                    proj.schema,
                )?)
            } else {
                narrowed
            };
        }
    }

    Ok(())
}

/// Static Non-Deterministic Update (NDU) hazard analyzer
/// (`CypherLean/Materialize/NduStateLayout.lean` `checkNduSafe`).
///
/// Detects non-deterministic functions (`now`, `random`, `rand`, `uuid`,
/// `current_timestamp`, `current_date`, `current_time`, `proctime`) evaluated in
/// filters, projections, or aggregate group keys over updating changelog streams
/// (inputs carrying `_updating_meta`), where re-evaluation during retractions can
/// diverge from the original insert.
pub(crate) fn detect_ndu_hazards(plan: &LogicalPlan) -> Vec<String> {
    let mut hazards = Vec::new();
    let _ = plan.apply(|node| {
        match node {
            LogicalPlan::Filter(f)
                if f.input
                    .schema()
                    .has_column_with_unqualified_name(arroyo_rpc::UPDATING_META_FIELD) =>
            {
                for fn_name in find_nondet_fns(&f.predicate) {
                    hazards.push(format!(
                        "non-deterministic function '{fn_name}' in Filter over updating stream"
                    ));
                }
            }
            LogicalPlan::Projection(p)
                if p.input
                    .schema()
                    .has_column_with_unqualified_name(arroyo_rpc::UPDATING_META_FIELD) =>
            {
                for expr in &p.expr {
                    for fn_name in find_nondet_fns(expr) {
                        hazards.push(format!(
                            "non-deterministic function '{fn_name}' in Projection over updating stream"
                        ));
                    }
                }
            }
            LogicalPlan::Aggregate(a)
                if a.input
                    .schema()
                    .has_column_with_unqualified_name(arroyo_rpc::UPDATING_META_FIELD) =>
            {
                for expr in &a.group_expr {
                    for fn_name in find_nondet_fns(expr) {
                        hazards.push(format!(
                            "non-deterministic function '{fn_name}' in GROUP BY over updating stream"
                        ));
                    }
                }
            }
            _ => {}
        }
        Ok(TreeNodeRecursion::Continue)
    });
    hazards
}

fn is_nondet_fn_name(name: &str) -> bool {
    matches!(
        name.to_lowercase().as_str(),
        "rand"
            | "random"
            | "now"
            | "current_timestamp"
            | "current_date"
            | "current_time"
            | "proctime"
            | "uuid"
    )
}

fn find_nondet_fns(expr: &Expr) -> Vec<String> {
    let mut found = Vec::new();
    let _ = expr.apply(|e| {
        if let Expr::ScalarFunction(sf) = e
            && is_nondet_fn_name(sf.func.name())
        {
            found.push(sf.func.name().to_string());
        }
        Ok(TreeNodeRecursion::Continue)
    });
    found
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tables::produce_optimized_plan;
    use crate::{ArroyoSchemaProvider, parse_sql};
    use crate::tables::Table;

    fn optimize_sql(ddl_and_query: &str) -> LogicalPlan {
        let mut provider = ArroyoSchemaProvider::new();
        let stmts = parse_sql(ddl_and_query).unwrap();
        let mut last = None;
        for stmt in stmts {
            if let Some(table) = Table::try_from_statement(&stmt, &provider).unwrap() {
                provider.insert_table(table);
            } else {
                last = Some(produce_optimized_plan(&stmt, &provider).unwrap());
            }
        }
        last.expect("expected a query statement")
    }

    #[test]
    fn test_propagate_equijoin_constants_to_both_sides() {
        let sql = r#"
        CREATE TABLE a (
            id BIGINT NOT NULL,
            val BIGINT
        ) WITH (
            connector = 'kafka',
            bootstrap_servers = 'localhost:9092',
            topic = 'a',
            type = 'source',
            format = 'json'
        );

        CREATE TABLE b (
            id BIGINT NOT NULL,
            score BIGINT
        ) WITH (
            connector = 'kafka',
            bootstrap_servers = 'localhost:9092',
            topic = 'b',
            type = 'source',
            format = 'json'
        );

        SELECT a.val, b.score
        FROM a JOIN b ON a.id = b.id
        WHERE a.id = 42;
        "#;

        let plan = optimize_sql(sql);
        let plan_str = format!("{}", plan.display_indent());
        assert!(
            plan_str.contains("a.id = Int64(42)") && plan_str.contains("b.id = Int64(42)"),
            "expected constant filter propagated to both sides of join, got:\n{plan_str}"
        );
    }

    #[test]
    fn test_case_predicate_inversion_and_pushdown() {
        let sql = r#"
        CREATE TABLE a (
            id BIGINT NOT NULL,
            val BIGINT
        ) WITH (
            connector = 'kafka',
            bootstrap_servers = 'localhost:9092',
            topic = 'a',
            type = 'source',
            format = 'json'
        );

        SELECT id, val
        FROM a
        WHERE CASE WHEN val > 10 THEN 'high' ELSE 'low' END = 'high';
        "#;

        let plan = optimize_sql(sql);
        let plan_str = format!("{}", plan.display_indent());
        assert!(
            plan_str.contains("a.val > Int64(10)") && !plan_str.contains("CASE"),
            "expected CASE predicate inverted to a.val > 10, got:\n{plan_str}"
        );
    }

    #[test]
    fn test_not_null_fold_on_non_nullable_column() {
        let sql = r#"
        CREATE TABLE a (
            id BIGINT NOT NULL,
            val BIGINT
        ) WITH (
            connector = 'kafka',
            bootstrap_servers = 'localhost:9092',
            topic = 'a',
            type = 'source',
            format = 'json'
        );

        SELECT id, val
        FROM a
        WHERE id IS NOT NULL AND val > 5;
        "#;

        let plan = optimize_sql(sql);
        let plan_str = format!("{}", plan.display_indent());
        assert!(
            !plan_str.contains("IS NOT NULL") && plan_str.contains("a.val > Int64(5)"),
            "expected id IS NOT NULL to be folded away, got:\n{plan_str}"
        );
    }
}

#[cfg(test)]
mod projection_tests {
    use super::*;
    use crate::tables::{Table, produce_optimized_plan};
    use crate::{ArroyoSchemaProvider, SqlConfig, parse_and_get_program, parse_sql};

    fn optimize_sql(ddl_and_query: &str) -> LogicalPlan {
        let mut provider = ArroyoSchemaProvider::new();
        let stmts = parse_sql(ddl_and_query).unwrap();
        let mut last = None;
        for stmt in stmts {
            if let Some(table) = Table::try_from_statement(&stmt, &provider).unwrap() {
                provider.insert_table(table);
            } else {
                last = Some(produce_optimized_plan(&stmt, &provider).unwrap());
            }
        }
        last.expect("expected a query statement")
    }

    #[test]
    fn test_join_state_width_pruning() {
        let sql = r#"
        CREATE TABLE orders (
            id BIGINT NOT NULL,
            customer_id BIGINT NOT NULL,
            unused_payload1 TEXT,
            unused_payload2 TEXT,
            amount BIGINT
        ) WITH (
            connector = 'kafka',
            bootstrap_servers = 'localhost:9092',
            topic = 'orders',
            type = 'source',
            format = 'json'
        );

        CREATE TABLE customers (
            id BIGINT NOT NULL,
            name TEXT,
            unused_bio TEXT,
            unused_notes TEXT
        ) WITH (
            connector = 'kafka',
            bootstrap_servers = 'localhost:9092',
            topic = 'customers',
            type = 'source',
            format = 'json'
        );

        SELECT orders.amount, customers.name
        FROM orders JOIN customers ON orders.customer_id = customers.id;
        "#;

        let plan = optimize_sql(sql);
        let plan_str = format!("{}", plan.display_indent());
        assert!(
            !plan_str.contains("unused_payload1")
                && !plan_str.contains("unused_payload2")
                && !plan_str.contains("unused_bio")
                && !plan_str.contains("unused_notes"),
            "expected unused columns pruned before join, got:\n{plan_str}"
        );
    }

    #[tokio::test]
    async fn test_watermark_column_preserved_while_pruning_unused_cols() {
        let sql = r#"
        CREATE TABLE events (
            id BIGINT NOT NULL,
            ts TIMESTAMP NOT NULL,
            unused_col TEXT,
            WATERMARK FOR ts AS ts - INTERVAL '5 seconds'
        ) WITH (
            connector = 'kafka',
            bootstrap_servers = 'localhost:9092',
            topic = 'events',
            type = 'source',
            format = 'json',
            event_time_field = 'ts'
        );

        SELECT id, COUNT(*) FROM events GROUP BY id, tumble(INTERVAL '1 minute');
        "#;

        // Must plan cleanly end-to-end even though `ts` is not selected in the query,
        // and `unused_col` should be pruned from the shuffle edge into the aggregate.
        let compiled = parse_and_get_program(sql, ArroyoSchemaProvider::new(), SqlConfig::default())
            .await
            .unwrap();
        let shuffle_edges: Vec<_> = compiled
            .program
            .graph
            .edge_weights()
            .filter(|e| e.edge_type == arroyo_datastream::logical::LogicalEdgeType::Shuffle)
            .collect();
        assert!(!shuffle_edges.is_empty(), "expected shuffle edge");
        let has_unused = shuffle_edges.iter().any(|e| {
            e.schema
                .schema
                .fields()
                .iter()
                .any(|f| f.name() == "unused_col")
        });
        assert!(
            !has_unused,
            "expected unused_col to be pruned from shuffle edges"
        );
    }
}

#[cfg(test)]
mod post_rewrite_tests {
    use crate::tables::{Insert, Table};
    use crate::{ArroyoSchemaProvider, parse_sql, rewrite_plan};

    #[test]
    fn test_filter_pushed_below_view_projection() {
        let sql = r#"
        CREATE TABLE events (
            id BIGINT NOT NULL,
            val BIGINT NOT NULL
        ) WITH (
            connector = 'kafka',
            bootstrap_servers = 'localhost:9092',
            topic = 'events',
            type = 'source',
            format = 'json'
        );

        CREATE VIEW doubled AS
        SELECT id, val * 2 AS doubled_val FROM events;

        SELECT id, doubled_val FROM doubled WHERE id = 7;
        "#;

        let mut provider = ArroyoSchemaProvider::new();
        let stmts = parse_sql(sql).unwrap();
        let mut final_plan = None;
        for stmt in stmts {
            if let Some(table) = Table::try_from_statement(&stmt, &provider).unwrap() {
                provider.insert_table(table);
            } else {
                let insert = Insert::try_from_statement(&stmt, &mut provider).unwrap();
                let lp = match insert {
                    Insert::Anonymous { logical_plan } => logical_plan,
                    Insert::InsertQuery { logical_plan, .. } => logical_plan,
                };
                final_plan = Some(rewrite_plan(lp, &provider).unwrap());
            }
        }
        let plan_str = format!("{}", final_plan.unwrap().display_indent());
        // The Filter(id = 7) should now sit directly above RemoteTableExtension (below the
        // view alias Projection), rather than above the outer Projection.
        let filter_pos = plan_str.find("Filter:").expect("expected Filter in plan");
        let remote_pos = plan_str
            .find("RemoteTableExtension")
            .expect("expected RemoteTableExtension in plan");
        let proj_positions: Vec<_> = plan_str.match_indices("Projection:").map(|(i, _)| i).collect();
        assert!(
            proj_positions.iter().any(|&p| p < filter_pos) && filter_pos < remote_pos,
            "expected Filter pushed below view Projection and above RemoteTableExtension, got:\n{plan_str}"
        );
    }
}

#[cfg(test)]
mod distinct_and_groupby_tests {
    use crate::tables::{Table, produce_optimized_plan};
    use crate::{ArroyoSchemaProvider, parse_sql};
    use datafusion::logical_expr::LogicalPlan;

    fn optimize_sql(ddl_and_query: &str) -> LogicalPlan {
        let mut provider = ArroyoSchemaProvider::new();
        let stmts = parse_sql(ddl_and_query).unwrap();
        let mut last = None;
        for stmt in stmts {
            if let Some(table) = Table::try_from_statement(&stmt, &provider).unwrap() {
                provider.insert_table(table);
            } else {
                last = Some(produce_optimized_plan(&stmt, &provider).unwrap());
            }
        }
        last.expect("expected a query statement")
    }

    #[test]
    fn test_eliminate_redundant_distinct_over_aggregate() {
        let sql = r#"
        CREATE TABLE events (
            k BIGINT NOT NULL,
            v BIGINT
        ) WITH (
            connector = 'kafka',
            bootstrap_servers = 'localhost:9092',
            topic = 'events',
            type = 'source',
            format = 'json'
        );

        SELECT DISTINCT k, w, c FROM (
            SELECT k, tumble(INTERVAL '1 minute') AS w, COUNT(*) AS c
            FROM events
            GROUP BY k, tumble(INTERVAL '1 minute')
        );
        "#;

        let plan = optimize_sql(sql);
        let plan_str = format!("{}", plan.display_indent());
        let agg_count = plan_str.matches("Aggregate:").count();
        assert_eq!(
            agg_count, 1,
            "expected redundant DISTINCT to be eliminated leaving 1 Aggregate, got:\n{plan_str}"
        );
    }

    #[test]
    fn test_minimize_group_by_via_equijoin() {
        let sql = r#"
        CREATE TABLE a (
            k BIGINT NOT NULL,
            v1 BIGINT
        ) WITH (
            connector = 'kafka',
            bootstrap_servers = 'localhost:9092',
            topic = 'a',
            type = 'source',
            format = 'json'
        );

        CREATE TABLE b (
            k BIGINT NOT NULL,
            v2 BIGINT
        ) WITH (
            connector = 'kafka',
            bootstrap_servers = 'localhost:9092',
            topic = 'b',
            type = 'source',
            format = 'json'
        );

        SELECT a.k, b.k, COUNT(*)
        FROM a JOIN b ON a.k = b.k
        GROUP BY a.k, b.k;
        "#;

        let plan = optimize_sql(sql);
        let plan_str = format!("{}", plan.display_indent());
        assert!(
            plan_str.contains("groupBy=[[a.k]]") && !plan_str.contains("groupBy=[[a.k, b.k]]"),
            "expected b.k minimized out of GROUP BY, got:\n{plan_str}"
        );
    }
}

#[cfg(test)]
mod lookup_preagg_tests {
    use crate::{ArroyoSchemaProvider, SqlConfig, parse_and_get_program};
    use arroyo_datastream::logical::OperatorName;

    #[tokio::test]
    async fn test_pre_agg_pushed_below_lookup_join() {
        let sql = r#"
        CREATE TABLE events (
            customer_id TEXT NOT NULL,
            amount BIGINT NOT NULL
        ) WITH (
            connector = 'kafka',
            bootstrap_servers = 'localhost:9092',
            topic = 'events',
            type = 'source',
            format = 'json'
        );

        CREATE TEMPORARY TABLE customers (
            customer_id TEXT METADATA FROM 'key' PRIMARY KEY,
            plan TEXT
        ) WITH (
            connector = 'redis',
            address = 'redis://localhost:6379',
            format = 'json',
            'lookup.cache.max_bytes' = 1000000,
            'lookup.cache.ttl' = interval '5' second
        );

        SELECT c.plan, COUNT(*) AS cnt, SUM(e.amount) AS total
        FROM events e
        JOIN customers c ON e.customer_id = c.customer_id
        GROUP BY c.plan, tumble(INTERVAL '1 minute');
        "#;

        let compiled = parse_and_get_program(sql, ArroyoSchemaProvider::new(), SqlConfig::default())
            .await
            .unwrap();

        let graph = &compiled.program.graph;
        let mut tumble_agg_count = 0;
        let mut lookup_join_nodes = Vec::new();
        for idx in graph.node_indices() {
            let node = &graph[idx];
            for (op, _) in node.operator_chain.iter() {
                if op.operator_name == OperatorName::TumblingWindowAggregate {
                    tumble_agg_count += 1;
                }
                if op.operator_name == OperatorName::LookupJoin {
                    lookup_join_nodes.push(idx);
                }
            }
        }
        assert_eq!(lookup_join_nodes.len(), 1, "expected 1 LookupJoin operator");
        assert_eq!(
            tumble_agg_count, 2,
            "expected pre-agg TumblingWindowAggregate before LookupJoin + rollup InstantWindow after"
        );
    }
}

#[cfg(test)]
mod window_topn_tests {
    use crate::extension::window_fn::WindowFunctionExtension;
    use crate::tables::{Insert, Table};
    use crate::{ArroyoSchemaProvider, parse_sql, rewrite_plan};
    use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
    use datafusion::logical_expr::{Extension, LogicalPlan};

    fn get_window_sort_fetch(sql: &str) -> Option<usize> {
        let mut provider = ArroyoSchemaProvider::new();
        let stmts = parse_sql(sql).unwrap();
        let mut final_plan = None;
        for stmt in stmts {
            if let Some(table) = Table::try_from_statement(&stmt, &provider).unwrap() {
                provider.insert_table(table);
            } else {
                let insert = Insert::try_from_statement(&stmt, &mut provider).unwrap();
                let lp = match insert {
                    Insert::Anonymous { logical_plan } => logical_plan,
                    Insert::InsertQuery { logical_plan, .. } => logical_plan,
                };
                final_plan = Some(rewrite_plan(lp, &provider).unwrap());
            }
        }
        let mut fetch = None;
        let _ = final_plan.unwrap().apply(|node| {
            if let LogicalPlan::Extension(Extension { node }) = node
                && let Some(ext) = node.as_any().downcast_ref::<WindowFunctionExtension>()
                && let LogicalPlan::Window(win) = &ext.window_plan
                && let LogicalPlan::Sort(sort) = win.input.as_ref()
            {
                fetch = sort.fetch;
            }
            Ok(TreeNodeRecursion::Continue)
        });
        fetch
    }

    #[test]
    fn test_window_top_n_fetch_pushed_for_single_partition_per_window() {
        let sql = r#"
        CREATE TABLE events (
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
                PARTITION BY window
                ORDER BY cnt DESC
            ) AS row_num
            FROM (
                SELECT tag, COUNT(*) AS cnt, tumble(INTERVAL '1 minute') AS window
                FROM events
                GROUP BY tag, window
            )
        ) WHERE row_num <= 5;
        "#;

        assert_eq!(get_window_sort_fetch(sql), Some(5));
    }

    #[test]
    fn test_window_top_n_fetch_not_pushed_with_extra_partition_key() {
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
            ) AS row_num
            FROM (
                SELECT region, tag, COUNT(*) AS cnt, tumble(INTERVAL '1 minute') AS window
                FROM events
                GROUP BY region, tag, window
            )
        ) WHERE row_num <= 5;
        "#;

        assert_eq!(get_window_sort_fetch(sql), None);
    }
}

#[cfg(test)]
mod view_inlining_tests {
    use crate::{ArroyoSchemaProvider, SqlConfig, parse_and_get_program};

    #[tokio::test]
    async fn test_single_use_view_inlined_and_prunes_unused_columns() {
        let sql = r#"
        CREATE TABLE events (
            id BIGINT NOT NULL,
            val BIGINT NOT NULL,
            unused_wide_col TEXT
        ) WITH (
            connector = 'kafka',
            bootstrap_servers = 'localhost:9092',
            topic = 'events',
            type = 'source',
            format = 'json'
        );

        CREATE VIEW v AS SELECT id, val, unused_wide_col FROM events;

        SELECT id, SUM(val) FROM v WHERE id > 10 GROUP BY id, tumble(INTERVAL '1 minute');
        "#;

        let compiled = parse_and_get_program(sql, ArroyoSchemaProvider::new(), SqlConfig::default())
            .await
            .unwrap();

        // Because `v` was inlined before OptimizeProjections, `unused_wide_col` must be
        // pruned from all shuffle edges!
        let shuffle_has_unused = compiled
            .program
            .graph
            .edge_weights()
            .filter(|e| e.edge_type == arroyo_datastream::logical::LogicalEdgeType::Shuffle)
            .any(|e| {
                e.schema
                    .schema
                    .fields()
                    .iter()
                    .any(|f| f.name() == "unused_wide_col")
            });
        assert!(
            !shuffle_has_unused,
            "expected unused_wide_col to be pruned through inlined single-use view"
        );
    }
}

#[cfg(test)]
mod range_prop_tests {
    use crate::tables::{Table, produce_optimized_plan};
    use crate::{ArroyoSchemaProvider, parse_sql};
    use datafusion::logical_expr::LogicalPlan;

    fn optimize_sql(ddl_and_query: &str) -> LogicalPlan {
        let mut provider = ArroyoSchemaProvider::new();
        let stmts = parse_sql(ddl_and_query).unwrap();
        let mut last = None;
        for stmt in stmts {
            if let Some(table) = Table::try_from_statement(&stmt, &provider).unwrap() {
                provider.insert_table(table);
            } else {
                last = Some(produce_optimized_plan(&stmt, &provider).unwrap());
            }
        }
        last.expect("expected a query statement")
    }

    #[test]
    fn test_propagate_range_and_in_list_across_equijoin() {
        let sql = r#"
        CREATE TABLE a (
            id BIGINT NOT NULL,
            val BIGINT
        ) WITH (
            connector = 'kafka',
            bootstrap_servers = 'localhost:9092',
            topic = 'a',
            type = 'source',
            format = 'json'
        );

        CREATE TABLE b (
            id BIGINT NOT NULL,
            score BIGINT
        ) WITH (
            connector = 'kafka',
            bootstrap_servers = 'localhost:9092',
            topic = 'b',
            type = 'source',
            format = 'json'
        );

        SELECT a.val, b.score
        FROM a JOIN b ON a.id = b.id
        WHERE a.id >= 100 AND a.id IN (100, 200, 300);
        "#;

        let plan = optimize_sql(sql);
        let plan_str = format!("{}", plan.display_indent());
        assert!(
            plan_str.contains("b.id >= Int64(100)")
                && (plan_str.contains("b.id IN") || plan_str.contains("b.id = Int64(200)")),
            "expected range and IN-list filters propagated to b, got:\n{plan_str}"
        );
    }
}

#[cfg(test)]
mod agg_simplify_tests {
    use crate::tables::{Table, produce_optimized_plan};
    use crate::{ArroyoSchemaProvider, parse_sql};
    use datafusion::logical_expr::LogicalPlan;

    fn optimize_sql(ddl_and_query: &str) -> LogicalPlan {
        let mut provider = ArroyoSchemaProvider::new();
        let stmts = parse_sql(ddl_and_query).unwrap();
        let mut last = None;
        for stmt in stmts {
            if let Some(table) = Table::try_from_statement(&stmt, &provider).unwrap() {
                provider.insert_table(table);
            } else {
                last = Some(produce_optimized_plan(&stmt, &provider).unwrap());
            }
        }
        last.expect("expected a query statement")
    }

    #[test]
    fn test_count_non_null_simplified_and_deduplicated_with_count_star() {
        let sql = r#"
        CREATE TABLE events (
            k BIGINT NOT NULL,
            non_null_id BIGINT NOT NULL
        ) WITH (
            connector = 'kafka',
            bootstrap_servers = 'localhost:9092',
            topic = 'events',
            type = 'source',
            format = 'json'
        );

        SELECT k, COUNT(*) AS c1, COUNT(non_null_id) AS c2
        FROM events
        GROUP BY k, tumble(INTERVAL '1 minute');
        "#;

        let plan = optimize_sql(sql);
        let plan_str = format!("{}", plan.display_indent());
        // `COUNT(non_null_id)` becomes `COUNT(1)`, deduplicates with `COUNT(*)`,
        // and `non_null_id` is pruned from the TableScan!
        assert!(
            plan_str.contains("aggr=[[count(Int64(1))]]")
                && !plan_str.contains("non_null_id"),
            "expected COUNT(non_null_id) simplified to COUNT(1), deduped, and pruned, got:\n{plan_str}"
        );
    }
}

#[cfg(test)]
mod join_opt_tests {
    use crate::tables::{Table, produce_optimized_plan};
    use crate::{ArroyoSchemaProvider, parse_sql};
    use datafusion::logical_expr::LogicalPlan;

    fn optimize_sql(ddl_and_query: &str) -> LogicalPlan {
        let mut provider = ArroyoSchemaProvider::new();
        let stmts = parse_sql(ddl_and_query).unwrap();
        let mut last = None;
        for stmt in stmts {
            if let Some(table) = Table::try_from_statement(&stmt, &provider).unwrap() {
                provider.insert_table(table);
            } else {
                last = Some(produce_optimized_plan(&stmt, &provider).unwrap());
            }
        }
        last.expect("expected a query statement")
    }

    #[test]
    fn test_three_way_join_reorders_filtered_stream_earlier() {
        let sql = r#"
        CREATE TABLE a (id BIGINT NOT NULL, v1 BIGINT)
        WITH (connector = 'kafka', bootstrap_servers = 'localhost:9092', topic = 'a', type = 'source', format = 'json');
        CREATE TABLE b (id BIGINT NOT NULL, v2 BIGINT)
        WITH (connector = 'kafka', bootstrap_servers = 'localhost:9092', topic = 'b', type = 'source', format = 'json');
        CREATE TABLE c (id BIGINT NOT NULL, flag BIGINT)
        WITH (connector = 'kafka', bootstrap_servers = 'localhost:9092', topic = 'c', type = 'source', format = 'json');

        SELECT a.v1, b.v2, c.flag
        FROM a
        JOIN b ON a.id = b.id
        JOIN c ON a.id = c.id
        WHERE c.flag = 1;
        "#;

        let plan = optimize_sql(sql);
        let plan_str = format!("{}", plan.display_indent());
        // Filtered stream `c` should now be joined with `a` BEFORE unfiltered `b`.
        let c_pos = plan_str.find("TableScan: c").expect("c scan");
        let b_pos = plan_str.find("TableScan: b").expect("b scan");
        assert!(
            c_pos < b_pos,
            "expected filtered stream c joined with a before unfiltered b, got:\n{plan_str}"
        );
    }
}

#[cfg(test)]
mod split_distinct_tests {
    use crate::{ArroyoSchemaProvider, SqlConfig, parse_and_get_program};
    use arroyo_datastream::logical::OperatorName;

    #[tokio::test]
    async fn test_windowed_count_distinct_splits_into_two_stages() {
        let sql = r#"
        CREATE TABLE events (
            tenant BIGINT NOT NULL,
            user_id BIGINT NOT NULL
        ) WITH (
            connector = 'kafka',
            bootstrap_servers = 'localhost:9092',
            topic = 'events',
            type = 'source',
            format = 'json'
        );

        SELECT tenant, COUNT(DISTINCT user_id) AS dau
        FROM events
        GROUP BY tenant, tumble(INTERVAL '1 minute');
        "#;

        let compiled = parse_and_get_program(sql, ArroyoSchemaProvider::new(), SqlConfig::default())
            .await
            .unwrap();

        let tumble_ops = compiled
            .program
            .graph
            .node_weights()
            .flat_map(|n| n.operator_chain.iter())
            .filter(|(op, _)| op.operator_name == OperatorName::TumblingWindowAggregate)
            .count();

        assert_eq!(
            tumble_ops, 2,
            "expected windowed COUNT(DISTINCT) to split into dedup stage + count stage"
        );
    }
}

#[cfg(test)]
mod ndu_tests {
    use super::detect_ndu_hazards;
    use crate::tables::{Insert, Table};
    use crate::{ArroyoSchemaProvider, parse_sql, rewrite_plan};

    fn plan_hazards(sql: &str) -> Vec<String> {
        let mut provider = ArroyoSchemaProvider::new();
        let stmts = parse_sql(sql).unwrap();
        let mut final_plan = None;
        for stmt in stmts {
            if let Some(table) = Table::try_from_statement(&stmt, &provider).unwrap() {
                provider.insert_table(table);
            } else {
                let insert = Insert::try_from_statement(&stmt, &mut provider).unwrap();
                let lp = match insert {
                    Insert::Anonymous { logical_plan } => logical_plan,
                    Insert::InsertQuery { logical_plan, .. } => logical_plan,
                };
                final_plan = Some(rewrite_plan(lp, &provider).unwrap());
            }
        }
        detect_ndu_hazards(&final_plan.unwrap())
    }

    #[test]
    fn test_detects_nondet_filter_over_updating_stream() {
        let sql = r#"
        CREATE TABLE cdc_orders (
            id BIGINT NOT NULL PRIMARY KEY,
            amount DOUBLE NOT NULL
        ) WITH (
            connector = 'kafka',
            bootstrap_servers = 'localhost:9092',
            topic = 'cdc_orders',
            type = 'source',
            format = 'debezium_json'
        );

        SELECT id, SUM(amount)
        FROM cdc_orders
        WHERE amount > random()
        GROUP BY id;
        "#;

        let hazards = plan_hazards(sql);
        assert!(
            hazards.iter().any(|h| h.contains("random") && h.contains("Filter")),
            "expected NDU hazard for random() in Filter over updating stream, got: {hazards:?}"
        );
    }

    #[test]
    fn test_no_ndu_hazard_for_append_only_or_deterministic_updating() {
        let sql = r#"
        CREATE TABLE events (
            id BIGINT NOT NULL,
            amount DOUBLE NOT NULL
        ) WITH (
            connector = 'kafka',
            bootstrap_servers = 'localhost:9092',
            topic = 'events',
            type = 'source',
            format = 'json'
        );

        SELECT id, amount FROM events WHERE amount > random();
        "#;

        assert!(plan_hazards(sql).is_empty());
    }
}
