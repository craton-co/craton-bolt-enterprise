// SPDX-License-Identifier: Apache-2.0

//! Shared plan, identity, cluster, and transaction types crossing the SPI boundary.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::fmt::Debug;

use serde::{Deserialize, Serialize};

use crate::device::{DeviceId, ExecutionTier};
use crate::error::{BoltError, BoltResult};

/// Maximum nesting depth permitted by [`LogicalPlan::validate_depth`].
pub const MAX_LOGICAL_PLAN_DEPTH: usize = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct TenantId(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct QueryId(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct StageId(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct SnapshotId(pub u64);

/// Logical SQL data types shared across core and enterprise extensions.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DataType {
    Bool,
    Int32,
    Int64,
    Float64,
    Utf8,
    Binary,
    TimestampNs,
    Decimal128 { precision: u8, scale: i8 },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ColumnDef {
    pub name: String,
    pub data_type: DataType,
    pub nullable: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Schema {
    pub columns: Vec<ColumnDef>,
}

/// Qualified table identifier (`catalog.namespace.table`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TableIdent {
    pub catalog: Option<String>,
    pub namespace: Vec<String>,
    pub name: String,
}

impl TableIdent {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            catalog: None,
            namespace: Vec::new(),
            name: name.into(),
        }
    }

    pub fn qualified(
        catalog: impl Into<String>,
        namespace: impl Into<String>,
        name: impl Into<String>,
    ) -> Self {
        Self {
            catalog: Some(catalog.into()),
            namespace: vec![namespace.into()],
            name: name.into(),
        }
    }

    pub fn full_name(&self) -> String {
        let mut cap = self.name.len();
        if let Some(c) = &self.catalog {
            cap += c.len() + 1;
        }
        for ns in &self.namespace {
            cap += ns.len() + 1;
        }
        let mut out = String::with_capacity(cap);
        if let Some(c) = &self.catalog {
            out.push_str(c);
            out.push('.');
        }
        for ns in &self.namespace {
            out.push_str(ns);
            out.push('.');
        }
        out.push_str(&self.name);
        out
    }

    /// Return a collision-free SQL double-quoted identifier (`"catalog"."ns"."table"`),
    /// escaping embedded `"` as `""` within each segment.
    pub fn quoted_name(&self) -> String {
        let mut cap = self.name.len() + 2;
        if let Some(c) = &self.catalog {
            cap += c.len() + 3;
        }
        for ns in &self.namespace {
            cap += ns.len() + 3;
        }
        let mut out = String::with_capacity(cap);
        let mut parts = self
            .catalog
            .iter()
            .chain(self.namespace.iter())
            .chain(std::iter::once(&self.name));
        if let Some(first) = parts.next() {
            push_quoted_segment(&mut out, first);
            for part in parts {
                out.push('.');
                push_quoted_segment(&mut out, part);
            }
        }
        out
    }
}

fn push_quoted_segment(out: &mut String, segment: &str) {
    out.push('"');
    let mut parts = segment.split('"');
    if let Some(first) = parts.next() {
        out.push_str(first);
        for part in parts {
            out.push_str("\"\"");
            out.push_str(part);
        }
    }
    out.push('"');
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum LiteralValue {
    Null,
    Bool(bool),
    Int64(i64),
    Float64(f64),
    Utf8(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BinaryOp {
    Eq,
    Neq,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
    Add,
    Sub,
    Mul,
    Div,
}

thread_local! {
    static DESER_DEPTH: Cell<usize> = const { Cell::new(0) };
}

struct DeserDepthGuard;

impl DeserDepthGuard {
    fn enter<E: serde::de::Error>() -> Result<Self, E> {
        DESER_DEPTH.with(|cell| {
            let depth = cell.get().saturating_add(1);
            // Match validate_combined_depth(): root is depth 1, so max child edge depth is MAX - 1.
            if depth >= MAX_LOGICAL_PLAN_DEPTH {
                return Err(E::custom(format!(
                    "nesting depth exceeds maximum of {MAX_LOGICAL_PLAN_DEPTH}"
                )));
            }
            cell.set(depth);
            Ok(Self)
        })
    }
}

impl Drop for DeserDepthGuard {
    fn drop(&mut self) {
        DESER_DEPTH.with(|cell| {
            cell.set(cell.get().saturating_sub(1));
        });
    }
}

fn deserialize_boxed_expr<'de, D>(deserializer: D) -> Result<Box<Expr>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let _guard = DeserDepthGuard::enter()?;
    Expr::deserialize(deserializer).map(Box::new)
}

fn deserialize_expr<'de, D>(deserializer: D) -> Result<Expr, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let _guard = DeserDepthGuard::enter()?;
    Expr::deserialize(deserializer)
}

fn deserialize_expr_vec<'de, D>(deserializer: D) -> Result<Vec<Expr>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct DepthExpr(Expr);

    impl<'de> Deserialize<'de> for DepthExpr {
        fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
        where
            D: serde::Deserializer<'de>,
        {
            let _guard = DeserDepthGuard::enter()?;
            Expr::deserialize(deserializer).map(DepthExpr)
        }
    }

    struct ExprVecVisitor;

    impl<'de> serde::de::Visitor<'de> for ExprVecVisitor {
        type Value = Vec<Expr>;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a sequence of expressions")
        }

        fn visit_seq<A>(self, mut seq: A) -> Result<Vec<Expr>, A::Error>
        where
            A: serde::de::SeqAccess<'de>,
        {
            let mut out = Vec::new();
            while let Some(DepthExpr(expr)) = seq.next_element()? {
                out.push(expr);
            }
            Ok(out)
        }
    }

    deserializer.deserialize_seq(ExprVecVisitor)
}

fn deserialize_boxed_plan<'de, D>(deserializer: D) -> Result<Box<LogicalPlan>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let _guard = DeserDepthGuard::enter()?;
    LogicalPlan::deserialize(deserializer).map(Box::new)
}

/// Minimal AST expression node used across SPI rewrite and planner hooks.
///
/// `Deserialize` enforces [`MAX_LOGICAL_PLAN_DEPTH`] at trust boundaries and `Drop` is
/// iterative. Callers constructing arbitrarily deep ASTs in-process should call
/// [`Expr::validate_depth`] before derived recursive `Clone`, `PartialEq`, `Debug`, or
/// `Serialize`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Expr {
    Column(String),
    Literal(LiteralValue),
    Binary {
        #[serde(deserialize_with = "deserialize_boxed_expr")]
        left: Box<Expr>,
        op: BinaryOp,
        #[serde(deserialize_with = "deserialize_boxed_expr")]
        right: Box<Expr>,
    },
    Not(#[serde(deserialize_with = "deserialize_boxed_expr")] Box<Expr>),
    MaskCall {
        func: String,
        #[serde(deserialize_with = "deserialize_boxed_expr")]
        arg: Box<Expr>,
    },
    AggCall {
        func: String,
        #[serde(deserialize_with = "deserialize_boxed_expr")]
        arg: Box<Expr>,
    },
    Alias {
        #[serde(deserialize_with = "deserialize_boxed_expr")]
        expr: Box<Expr>,
        name: String,
    },
}

/// Minimal logical plan AST intercepted by security, catalog, and distributed planners.
///
/// `Deserialize` enforces [`MAX_LOGICAL_PLAN_DEPTH`] at trust boundaries and `Drop` is
/// iterative. Callers constructing arbitrarily deep ASTs in-process should call
/// [`LogicalPlan::validate_depth`] or [`LogicalPlan::validate_combined_depth`] before
/// derived recursive `Clone`, `PartialEq`, `Debug`, or `Serialize`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum LogicalPlan {
    TableScan {
        table: TableIdent,
        projection: Option<Vec<String>>,
        snapshot: Option<SnapshotId>,
        branch: Option<String>,
    },
    Filter {
        #[serde(deserialize_with = "deserialize_expr")]
        predicate: Expr,
        #[serde(deserialize_with = "deserialize_boxed_plan")]
        input: Box<LogicalPlan>,
    },
    Projection {
        #[serde(deserialize_with = "deserialize_expr_vec")]
        exprs: Vec<Expr>,
        #[serde(deserialize_with = "deserialize_boxed_plan")]
        input: Box<LogicalPlan>,
    },
    Aggregate {
        #[serde(deserialize_with = "deserialize_expr_vec")]
        group_by: Vec<Expr>,
        #[serde(deserialize_with = "deserialize_expr_vec")]
        aggr_exprs: Vec<Expr>,
        #[serde(deserialize_with = "deserialize_boxed_plan")]
        input: Box<LogicalPlan>,
    },
    Join {
        #[serde(deserialize_with = "deserialize_boxed_plan")]
        left: Box<LogicalPlan>,
        #[serde(deserialize_with = "deserialize_boxed_plan")]
        right: Box<LogicalPlan>,
        on_left: String,
        on_right: String,
    },
    Sort {
        by: Vec<String>,
        #[serde(deserialize_with = "deserialize_boxed_plan")]
        input: Box<LogicalPlan>,
    },
    Limit {
        count: usize,
        #[serde(deserialize_with = "deserialize_boxed_plan")]
        input: Box<LogicalPlan>,
    },
    /// Placeholder replacing an upstream child stage in a fragmented distributed DAG.
    ExchangeScan { stage_id: StageId },
}

impl Expr {
    /// Iteratively verify that this expression's nesting depth does not exceed
    /// [`MAX_LOGICAL_PLAN_DEPTH`], guarding recursive walkers against stack overflow.
    pub fn validate_depth(&self) -> BoltResult<()> {
        self.validate_depth_from(1)
    }

    fn validate_depth_from(&self, start_depth: usize) -> BoltResult<()> {
        let mut stack = vec![(self, start_depth)];
        while let Some((expr, depth)) = stack.pop() {
            if depth > MAX_LOGICAL_PLAN_DEPTH {
                return Err(BoltError::InvalidArgument(format!(
                    "expression nesting depth exceeds maximum of {MAX_LOGICAL_PLAN_DEPTH}"
                )));
            }
            let next = depth + 1;
            match expr {
                Self::Column(_) | Self::Literal(_) => {}
                Self::Binary { left, right, .. } => {
                    stack.push((right, next));
                    stack.push((left, next));
                }
                Self::Not(inner)
                | Self::MaskCall { arg: inner, .. }
                | Self::AggCall { arg: inner, .. }
                | Self::Alias { expr: inner, .. } => stack.push((inner, next)),
            }
        }
        Ok(())
    }
}

impl LogicalPlan {
    /// Iteratively verify that this plan's nesting depth (and all nested [`Expr`] trees)
    /// do not exceed [`MAX_LOGICAL_PLAN_DEPTH`], guarding recursive walkers against stack overflow.
    ///
    /// # Examples
    ///
    /// ```
    /// use bolt_core_spi::{LogicalPlan, TableIdent};
    ///
    /// let plan = LogicalPlan::TableScan {
    ///     table: TableIdent::new("orders"),
    ///     projection: Some(vec!["id".into()]),
    ///     snapshot: None,
    ///     branch: None,
    /// };
    /// assert!(plan.validate_depth().is_ok());
    /// ```
    pub fn validate_depth(&self) -> BoltResult<()> {
        self.validate_depth_inner(false)
    }

    /// Iteratively verify that the combined plan + expression nesting depth does
    /// not exceed [`MAX_LOGICAL_PLAN_DEPTH`].
    ///
    /// Unlike [`Self::validate_depth`], which validates plan depth and each
    /// attached [`Expr`] tree independently, this enforces a single depth budget
    /// across plan-to-expression transitions so a 100-deep plan holding a 30-deep
    /// predicate cannot exceed the combined cap.
    pub fn validate_combined_depth(&self) -> BoltResult<()> {
        self.validate_depth_inner(true)
    }

    fn validate_depth_inner(&self, combined: bool) -> BoltResult<()> {
        if matches!(self, Self::TableScan { .. } | Self::ExchangeScan { .. }) {
            return Ok(());
        }
        let mut stack = vec![(self, 1usize)];
        while let Some((node, depth)) = stack.pop() {
            if depth > MAX_LOGICAL_PLAN_DEPTH {
                return Err(BoltError::InvalidArgument(format!(
                    "logical plan nesting depth exceeds maximum of {MAX_LOGICAL_PLAN_DEPTH}"
                )));
            }
            let next = depth + 1;
            let expr_start = if combined { next } else { 1 };
            match node {
                Self::TableScan { .. } | Self::ExchangeScan { .. } => {}
                Self::Filter { predicate, input } => {
                    predicate.validate_depth_from(expr_start)?;
                    stack.push((input, next));
                }
                Self::Projection { exprs, input } => {
                    for e in exprs {
                        e.validate_depth_from(expr_start)?;
                    }
                    stack.push((input, next));
                }
                Self::Aggregate {
                    group_by,
                    aggr_exprs,
                    input,
                } => {
                    for e in group_by {
                        e.validate_depth_from(expr_start)?;
                    }
                    for e in aggr_exprs {
                        e.validate_depth_from(expr_start)?;
                    }
                    stack.push((input, next));
                }
                Self::Sort { input, .. } | Self::Limit { input, .. } => stack.push((input, next)),
                Self::Join { left, right, .. } => {
                    stack.push((right, next));
                    stack.push((left, next));
                }
            }
        }
        Ok(())
    }
}

impl Drop for Expr {
    fn drop(&mut self) {
        if matches!(self, Self::Column(_) | Self::Literal(_)) {
            return;
        }
        let mut stack = Vec::new();
        push_expr_children(self, &mut stack);
        while let Some(mut node) = stack.pop() {
            push_expr_children(&mut node, &mut stack);
        }
    }
}

fn push_expr_children(expr: &mut Expr, stack: &mut Vec<Expr>) {
    let mut take_if_nested = |child: &mut Box<Expr>| {
        if !matches!(**child, Expr::Column(_) | Expr::Literal(_)) {
            stack.push(std::mem::replace(
                child.as_mut(),
                Expr::Literal(LiteralValue::Null),
            ));
        }
    };
    match expr {
        Expr::Column(_) | Expr::Literal(_) => {}
        Expr::Binary { left, right, .. } => {
            take_if_nested(left);
            take_if_nested(right);
        }
        Expr::Not(inner)
        | Expr::MaskCall { arg: inner, .. }
        | Expr::AggCall { arg: inner, .. }
        | Expr::Alias { expr: inner, .. } => take_if_nested(inner),
    }
}

impl Drop for LogicalPlan {
    fn drop(&mut self) {
        if matches!(self, Self::TableScan { .. } | Self::ExchangeScan { .. }) {
            return;
        }
        let mut stack = Vec::new();
        push_plan_children(self, &mut stack);
        while let Some(mut node) = stack.pop() {
            push_plan_children(&mut node, &mut stack);
        }
    }
}

fn push_plan_children(plan: &mut LogicalPlan, stack: &mut Vec<LogicalPlan>) {
    let mut take_if_nested = |child: &mut Box<LogicalPlan>| {
        if !matches!(
            **child,
            LogicalPlan::TableScan { .. } | LogicalPlan::ExchangeScan { .. }
        ) {
            stack.push(std::mem::replace(
                child.as_mut(),
                LogicalPlan::ExchangeScan {
                    stage_id: StageId(0),
                },
            ));
        }
    };
    match plan {
        LogicalPlan::TableScan { .. } | LogicalPlan::ExchangeScan { .. } => {}
        LogicalPlan::Filter { input, .. }
        | LogicalPlan::Projection { input, .. }
        | LogicalPlan::Aggregate { input, .. }
        | LogicalPlan::Sort { input, .. }
        | LogicalPlan::Limit { input, .. } => take_if_nested(input),
        LogicalPlan::Join { left, right, .. } => {
            take_if_nested(left);
            take_if_nested(right);
        }
    }
}

/// Authenticated session context propagated through every SPI hook.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionContext {
    pub query_id: QueryId,
    pub tenant_id: TenantId,
    pub user: String,
    pub roles: Vec<String>,
    pub attributes: BTreeMap<String, String>,
    pub source_ip: Option<String>,
}

/// Structured audit event emitted by `SecurityAndGovernanceHook`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuditRecord {
    pub timestamp_ms: u64,
    pub query_id: QueryId,
    pub tenant_id: TenantId,
    pub user: String,
    pub action: String,
    pub tables: Vec<String>,
    pub columns: Vec<String>,
    pub policy_decisions: Vec<String>,
    pub sanitized_sql: Option<String>,
    pub succeeded: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NodeInfo {
    pub node_id: String,
    pub endpoint: String,
    pub gpus: Vec<DeviceId>,
    pub vram_bytes_per_gpu: u64,
    pub rdma_capable: bool,
    pub nvlink_bandwidth_gbps: f64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ClusterTopology {
    pub nodes: Vec<NodeInfo>,
}

impl ClusterTopology {
    pub fn total_gpus(&self) -> usize {
        self.nodes.iter().map(|n| n.gpus.len()).sum()
    }
}

#[derive(Debug, Clone)]
pub struct QueryMemoryContext {
    pub query_id: QueryId,
    pub tenant_id: TenantId,
    pub operator_name: String,
    pub spillable: bool,
}

/// Raw allocation handle returned by [`crate::spi::DeviceAllocatorSpi::allocate`].
/// Prefer [`crate::spi::ScopedDeviceAllocation`] for automatic release on drop or unwind.
#[must_use]
#[derive(Debug)]
pub struct RawDeviceAllocation {
    pub device: DeviceId,
    pub bytes: usize,
    pub align: usize,
    pub tenant: TenantId,
    pub handle_id: u64,
}

/// Reservation permit returned by [`crate::spi::DeviceAllocatorSpi::reserve_or_spill`].
/// Prefer [`crate::spi::ScopedReservationPermit`] for automatic release on drop or unwind.
#[must_use]
#[derive(Debug)]
pub struct ReservationPermit {
    pub permit_id: u64,
    pub device: DeviceId,
    pub tenant: TenantId,
    pub reserved_bytes: usize,
    /// Exact VRAM bytes currently charged to the device for this permit (excluding spilled/evicted bytes).
    pub vram_bytes: usize,
    pub spilled_bytes: usize,
    pub tier: ExecutionTier,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResolvedTableHandle {
    pub ident: TableIdent,
    pub snapshot_id: SnapshotId,
    pub schema: Schema,
    pub data_files: Vec<String>,
    pub row_filter_sql: Option<String>,
    pub column_masks: BTreeMap<String, String>,
    pub vended_credential_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TableTransaction {
    pub ident: TableIdent,
    pub base_snapshot: SnapshotId,
    pub added_files: Vec<String>,
    pub removed_files: Vec<String>,
}

/// Trait object returned by [`crate::spi::PhysicalPlannerSpi::plan_distributed`].
pub trait DistributedExecutionPlan: Send + Sync + Debug {
    fn execution_tier(&self) -> ExecutionTier;
    fn stage_count(&self) -> usize;
    fn estimated_cost(&self) -> f64;
    fn describe(&self) -> String;
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::de::value::{MapDeserializer, SeqDeserializer, StrDeserializer};
    use serde::de::{
        DeserializeSeed, Deserializer, EnumAccess, IntoDeserializer, MapAccess, VariantAccess,
        Visitor,
    };

    #[derive(Debug)]
    struct TestDeErr(String);

    impl std::fmt::Display for TestDeErr {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str(&self.0)
        }
    }

    impl std::error::Error for TestDeErr {}

    impl serde::de::Error for TestDeErr {
        fn custom<T: std::fmt::Display>(msg: T) -> Self {
            Self(msg.to_string())
        }
    }

    macro_rules! forward_unimpl {
        ($($method:ident),* $(,)?) => {
            $(
                fn $method<V: Visitor<'de>>(self, _visitor: V) -> Result<V::Value, Self::Error> {
                    Err(TestDeErr(concat!("unsupported: ", stringify!($method)).into()))
                }
            )*
        };
    }

    macro_rules! impl_enum_only_de {
        ($ty:ty) => {
            impl<'de> Deserializer<'de> for $ty {
                type Error = TestDeErr;

                fn deserialize_enum<V: Visitor<'de>>(
                    self,
                    _name: &'static str,
                    _variants: &'static [&'static str],
                    visitor: V,
                ) -> Result<V::Value, Self::Error> {
                    visitor.visit_enum(self)
                }

                fn deserialize_ignored_any<V: Visitor<'de>>(
                    self,
                    visitor: V,
                ) -> Result<V::Value, Self::Error> {
                    visitor.visit_unit()
                }

                serde::forward_to_deserialize_any! {
                    bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
                    bytes byte_buf option unit unit_struct newtype_struct seq tuple
                    tuple_struct map struct identifier
                }

                forward_unimpl!(deserialize_any);
            }
        };
    }

    struct DeepPlanDe {
        limits: usize,
        leaf: DeepPlanLeaf,
    }

    enum DeepPlanLeaf {
        Exchange,
        Filter { expr_nots: usize },
        Projection { expr_count: usize },
    }

    impl_enum_only_de!(DeepPlanDe);

    impl<'de> EnumAccess<'de> for DeepPlanDe {
        type Error = TestDeErr;
        type Variant = Self;

        fn variant_seed<V: DeserializeSeed<'de>>(
            self,
            seed: V,
        ) -> Result<(V::Value, Self::Variant), Self::Error> {
            let name = if self.limits > 0 {
                "Limit"
            } else {
                match self.leaf {
                    DeepPlanLeaf::Exchange => "ExchangeScan",
                    DeepPlanLeaf::Filter { .. } => "Filter",
                    DeepPlanLeaf::Projection { .. } => "Projection",
                }
            };
            let v = seed.deserialize(StrDeserializer::<TestDeErr>::new(name))?;
            Ok((v, self))
        }
    }

    impl<'de> VariantAccess<'de> for DeepPlanDe {
        type Error = TestDeErr;

        fn unit_variant(self) -> Result<(), Self::Error> {
            Err(TestDeErr("unexpected unit variant".into()))
        }

        fn newtype_variant_seed<T: DeserializeSeed<'de>>(
            self,
            _seed: T,
        ) -> Result<T::Value, Self::Error> {
            Err(TestDeErr("unexpected newtype variant".into()))
        }

        fn tuple_variant<V: Visitor<'de>>(
            self,
            _len: usize,
            _visitor: V,
        ) -> Result<V::Value, Self::Error> {
            Err(TestDeErr("unexpected tuple variant".into()))
        }

        fn struct_variant<V: Visitor<'de>>(
            self,
            _fields: &'static [&'static str],
            visitor: V,
        ) -> Result<V::Value, Self::Error> {
            if self.limits > 0 {
                struct LimitMap {
                    step: u8,
                    next: Option<DeepPlanDe>,
                }
                impl<'de> MapAccess<'de> for LimitMap {
                    type Error = TestDeErr;
                    fn next_key_seed<K: DeserializeSeed<'de>>(
                        &mut self,
                        seed: K,
                    ) -> Result<Option<K::Value>, Self::Error> {
                        let key = match self.step {
                            0 => "count",
                            1 => "input",
                            _ => return Ok(None),
                        };
                        self.step += 1;
                        seed.deserialize(StrDeserializer::new(key)).map(Some)
                    }
                    fn next_value_seed<W: DeserializeSeed<'de>>(
                        &mut self,
                        seed: W,
                    ) -> Result<W::Value, Self::Error> {
                        if self.step == 1 {
                            seed.deserialize(1usize.into_deserializer())
                        } else {
                            seed.deserialize(self.next.take().unwrap())
                        }
                    }
                }
                visitor.visit_map(LimitMap {
                    step: 0,
                    next: Some(DeepPlanDe {
                        limits: self.limits - 1,
                        leaf: self.leaf,
                    }),
                })
            } else {
                match self.leaf {
                    DeepPlanLeaf::Exchange => {
                        struct NewtypeU64(u64);
                        impl<'de> Deserializer<'de> for NewtypeU64 {
                            type Error = TestDeErr;
                            fn deserialize_newtype_struct<W: Visitor<'de>>(
                                self,
                                _name: &'static str,
                                visitor: W,
                            ) -> Result<W::Value, Self::Error> {
                                visitor.visit_newtype_struct(self.0.into_deserializer())
                            }
                            serde::forward_to_deserialize_any! {
                                bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
                                bytes byte_buf option unit unit_struct seq tuple tuple_struct map
                                struct enum identifier ignored_any
                            }
                            forward_unimpl!(deserialize_any);
                        }
                        impl<'de> IntoDeserializer<'de, TestDeErr> for NewtypeU64 {
                            type Deserializer = Self;
                            fn into_deserializer(self) -> Self {
                                self
                            }
                        }
                        let entries = [("stage_id", NewtypeU64(7))];
                        visitor.visit_map(MapDeserializer::new(entries.into_iter()))
                    }
                    DeepPlanLeaf::Filter { expr_nots } => {
                        struct FilterMap {
                            step: u8,
                            expr_nots: usize,
                        }
                        impl<'de> MapAccess<'de> for FilterMap {
                            type Error = TestDeErr;
                            fn next_key_seed<K: DeserializeSeed<'de>>(
                                &mut self,
                                seed: K,
                            ) -> Result<Option<K::Value>, Self::Error> {
                                let key = match self.step {
                                    0 => "predicate",
                                    1 => "input",
                                    _ => return Ok(None),
                                };
                                self.step += 1;
                                seed.deserialize(StrDeserializer::new(key)).map(Some)
                            }
                            fn next_value_seed<W: DeserializeSeed<'de>>(
                                &mut self,
                                seed: W,
                            ) -> Result<W::Value, Self::Error> {
                                if self.step == 1 {
                                    seed.deserialize(DeepExprDe::Not(self.expr_nots))
                                } else {
                                    seed.deserialize(DeepPlanDe {
                                        limits: 0,
                                        leaf: DeepPlanLeaf::Exchange,
                                    })
                                }
                            }
                        }
                        visitor.visit_map(FilterMap { step: 0, expr_nots })
                    }
                    DeepPlanLeaf::Projection { expr_count } => {
                        struct ProjMap {
                            step: u8,
                            expr_count: usize,
                        }
                        impl<'de> MapAccess<'de> for ProjMap {
                            type Error = TestDeErr;
                            fn next_key_seed<K: DeserializeSeed<'de>>(
                                &mut self,
                                seed: K,
                            ) -> Result<Option<K::Value>, Self::Error> {
                                let key = match self.step {
                                    0 => "exprs",
                                    1 => "input",
                                    _ => return Ok(None),
                                };
                                self.step += 1;
                                seed.deserialize(StrDeserializer::new(key)).map(Some)
                            }
                            fn next_value_seed<W: DeserializeSeed<'de>>(
                                &mut self,
                                seed: W,
                            ) -> Result<W::Value, Self::Error> {
                                if self.step == 1 {
                                    let items = (0..self.expr_count).map(|_| DeepExprDe::Not(0));
                                    seed.deserialize(SeqDeserializer::new(items))
                                } else {
                                    seed.deserialize(DeepPlanDe {
                                        limits: 0,
                                        leaf: DeepPlanLeaf::Exchange,
                                    })
                                }
                            }
                        }
                        visitor.visit_map(ProjMap {
                            step: 0,
                            expr_count,
                        })
                    }
                }
            }
        }
    }

    enum DeepExprDe {
        Not(usize),
        BalancedBinary(usize),
    }

    impl_enum_only_de!(DeepExprDe);

    impl<'de> IntoDeserializer<'de, TestDeErr> for DeepExprDe {
        type Deserializer = Self;

        fn into_deserializer(self) -> Self {
            self
        }
    }

    impl<'de> EnumAccess<'de> for DeepExprDe {
        type Error = TestDeErr;
        type Variant = Self;

        fn variant_seed<V: DeserializeSeed<'de>>(
            self,
            seed: V,
        ) -> Result<(V::Value, Self::Variant), Self::Error> {
            let name = match self {
                Self::Not(0) | Self::BalancedBinary(0) => "Column",
                Self::Not(_) => "Not",
                Self::BalancedBinary(_) => "Binary",
            };
            let v = seed.deserialize(StrDeserializer::<TestDeErr>::new(name))?;
            Ok((v, self))
        }
    }

    impl<'de> VariantAccess<'de> for DeepExprDe {
        type Error = TestDeErr;

        fn unit_variant(self) -> Result<(), Self::Error> {
            Err(TestDeErr("unexpected unit variant".into()))
        }

        fn newtype_variant_seed<T: DeserializeSeed<'de>>(
            self,
            seed: T,
        ) -> Result<T::Value, Self::Error> {
            match self {
                Self::Not(0) | Self::BalancedBinary(0) => {
                    seed.deserialize(StrDeserializer::new("x"))
                }
                Self::Not(n) => seed.deserialize(Self::Not(n - 1)),
                Self::BalancedBinary(_) => Err(TestDeErr("unexpected binary".into())),
            }
        }

        fn tuple_variant<V: Visitor<'de>>(
            self,
            _len: usize,
            _visitor: V,
        ) -> Result<V::Value, Self::Error> {
            Err(TestDeErr("unexpected tuple variant".into()))
        }

        fn struct_variant<V: Visitor<'de>>(
            self,
            _fields: &'static [&'static str],
            visitor: V,
        ) -> Result<V::Value, Self::Error> {
            let Self::BalancedBinary(n) = self else {
                return Err(TestDeErr("unexpected struct variant".into()));
            };
            struct BinMap {
                step: u8,
                child: usize,
            }
            impl<'de> MapAccess<'de> for BinMap {
                type Error = TestDeErr;
                fn next_key_seed<K: DeserializeSeed<'de>>(
                    &mut self,
                    seed: K,
                ) -> Result<Option<K::Value>, Self::Error> {
                    let key = match self.step {
                        0 => "left",
                        1 => "op",
                        2 => "right",
                        _ => return Ok(None),
                    };
                    self.step += 1;
                    seed.deserialize(StrDeserializer::new(key)).map(Some)
                }
                fn next_value_seed<W: DeserializeSeed<'de>>(
                    &mut self,
                    seed: W,
                ) -> Result<W::Value, Self::Error> {
                    match self.step {
                        1 | 3 => seed.deserialize(DeepExprDe::BalancedBinary(self.child)),
                        _ => seed.deserialize(EnumStr("Add")),
                    }
                }
            }
            visitor.visit_map(BinMap {
                step: 0,
                child: n - 1,
            })
        }
    }

    struct EnumStr(&'static str);

    impl_enum_only_de!(EnumStr);

    impl<'de> EnumAccess<'de> for EnumStr {
        type Error = TestDeErr;
        type Variant = Self;
        fn variant_seed<V: DeserializeSeed<'de>>(
            self,
            seed: V,
        ) -> Result<(V::Value, Self::Variant), Self::Error> {
            let v = seed.deserialize(StrDeserializer::<TestDeErr>::new(self.0))?;
            Ok((v, self))
        }
    }

    impl<'de> VariantAccess<'de> for EnumStr {
        type Error = TestDeErr;
        fn unit_variant(self) -> Result<(), Self::Error> {
            Ok(())
        }
        fn newtype_variant_seed<T: DeserializeSeed<'de>>(
            self,
            _seed: T,
        ) -> Result<T::Value, Self::Error> {
            Err(TestDeErr("expected unit".into()))
        }
        fn tuple_variant<V: Visitor<'de>>(
            self,
            _len: usize,
            _visitor: V,
        ) -> Result<V::Value, Self::Error> {
            Err(TestDeErr("expected unit".into()))
        }
        fn struct_variant<V: Visitor<'de>>(
            self,
            _fields: &'static [&'static str],
            _visitor: V,
        ) -> Result<V::Value, Self::Error> {
            Err(TestDeErr("expected unit".into()))
        }
    }

    #[test]
    fn deserialize_enforces_max_depth_and_resets_guard() {
        // Exact boundary passes for LogicalPlan and Expr.
        let ok_plan = LogicalPlan::deserialize(DeepPlanDe {
            limits: MAX_LOGICAL_PLAN_DEPTH - 1,
            leaf: DeepPlanLeaf::Exchange,
        })
        .expect("plan at MAX_LOGICAL_PLAN_DEPTH must deserialize");
        assert!(ok_plan.validate_combined_depth().is_ok());

        let ok_expr = Expr::deserialize(DeepExprDe::Not(MAX_LOGICAL_PLAN_DEPTH - 1))
            .expect("expr at MAX_LOGICAL_PLAN_DEPTH must deserialize");
        assert!(ok_expr.validate_depth().is_ok());

        // Deeply nested plans and exprs fail cleanly with no stack overflow.
        for limits in [MAX_LOGICAL_PLAN_DEPTH, 10_000] {
            let err = LogicalPlan::deserialize(DeepPlanDe {
                limits,
                leaf: DeepPlanLeaf::Exchange,
            })
            .unwrap_err();
            assert!(err.0.contains("nesting depth exceeds maximum"));
            assert_eq!(DESER_DEPTH.with(Cell::get), 0);
        }
        for nots in [MAX_LOGICAL_PLAN_DEPTH, 10_000] {
            let err = Expr::deserialize(DeepExprDe::Not(nots)).unwrap_err();
            assert!(err.0.contains("nesting depth exceeds maximum"));
            assert_eq!(DESER_DEPTH.with(Cell::get), 0);
        }

        // Combined plan + Filter.predicate depth enforced.
        let ok_combined = LogicalPlan::deserialize(DeepPlanDe {
            limits: 99,
            leaf: DeepPlanLeaf::Filter { expr_nots: 27 },
        })
        .expect("combined depth 128 must succeed");
        assert!(ok_combined.validate_combined_depth().is_ok());

        let bad_combined = LogicalPlan::deserialize(DeepPlanDe {
            limits: 99,
            leaf: DeepPlanLeaf::Filter { expr_nots: 28 },
        })
        .unwrap_err();
        assert!(bad_combined.0.contains("nesting depth exceeds maximum"));
        assert_eq!(DESER_DEPTH.with(Cell::get), 0);

        // Projection empty exprs allowed at depth MAX-1; non-empty rejected when child hits MAX+1.
        assert!(LogicalPlan::deserialize(DeepPlanDe {
            limits: MAX_LOGICAL_PLAN_DEPTH - 2,
            leaf: DeepPlanLeaf::Projection { expr_count: 0 },
        })
        .is_ok());
        assert!(LogicalPlan::deserialize(DeepPlanDe {
            limits: MAX_LOGICAL_PLAN_DEPTH - 1,
            leaf: DeepPlanLeaf::Projection { expr_count: 1 },
        })
        .is_err());
        assert_eq!(DESER_DEPTH.with(Cell::get), 0);

        // Sibling branches release depth guard (2^10 = 1024 leaves, depth 11 <= 128).
        let balanced = Expr::deserialize(DeepExprDe::BalancedBinary(10))
            .expect("balanced binary tree of depth 11 must succeed");
        assert!(balanced.validate_depth().is_ok());
        assert_eq!(DESER_DEPTH.with(Cell::get), 0);

        // Subsequent normal deserializations on the same thread still succeed.
        let follow_up = LogicalPlan::deserialize(DeepPlanDe {
            limits: 2,
            leaf: DeepPlanLeaf::Exchange,
        })
        .expect("normal deserialization after error must succeed");
        assert!(follow_up.validate_combined_depth().is_ok());
    }

    #[test]
    fn deser_depth_guard_resets_after_panicking_deserializer() {
        struct PanicDe;

        impl<'de> Deserializer<'de> for PanicDe {
            type Error = TestDeErr;

            fn deserialize_any<V: Visitor<'de>>(
                self,
                _visitor: V,
            ) -> Result<V::Value, Self::Error> {
                assert_eq!(
                    DESER_DEPTH.with(Cell::get),
                    1,
                    "guard must be active before panic"
                );
                panic!("simulated deserializer panic");
            }

            serde::forward_to_deserialize_any! {
                bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
                bytes byte_buf option unit unit_struct newtype_struct seq tuple
                tuple_struct map struct enum identifier ignored_any
            }
        }

        struct OuterNotDe;

        impl_enum_only_de!(OuterNotDe);

        impl<'de> EnumAccess<'de> for OuterNotDe {
            type Error = TestDeErr;
            type Variant = Self;
            fn variant_seed<V: DeserializeSeed<'de>>(
                self,
                seed: V,
            ) -> Result<(V::Value, Self::Variant), Self::Error> {
                let v = seed.deserialize(StrDeserializer::<TestDeErr>::new("Not"))?;
                Ok((v, self))
            }
        }

        impl<'de> VariantAccess<'de> for OuterNotDe {
            type Error = TestDeErr;
            fn unit_variant(self) -> Result<(), Self::Error> {
                Err(TestDeErr("expected newtype".into()))
            }
            fn newtype_variant_seed<T: DeserializeSeed<'de>>(
                self,
                seed: T,
            ) -> Result<T::Value, Self::Error> {
                seed.deserialize(PanicDe)
            }
            fn tuple_variant<V: Visitor<'de>>(
                self,
                _len: usize,
                _visitor: V,
            ) -> Result<V::Value, Self::Error> {
                Err(TestDeErr("expected newtype".into()))
            }
            fn struct_variant<V: Visitor<'de>>(
                self,
                _fields: &'static [&'static str],
                _visitor: V,
            ) -> Result<V::Value, Self::Error> {
                Err(TestDeErr("expected newtype".into()))
            }
        }

        assert_eq!(DESER_DEPTH.with(Cell::get), 0);
        let result = std::panic::catch_unwind(|| {
            let _ = Expr::deserialize(OuterNotDe);
        });
        assert!(result.is_err(), "panicking deserializer must unwind");
        assert_eq!(
            DESER_DEPTH.with(Cell::get),
            0,
            "DeserDepthGuard must reset DESER_DEPTH to 0 on unwind"
        );
    }

    #[test]
    fn projection_expr_vec_deser_and_cluster_topology_total_gpus() {
        let proj = LogicalPlan::deserialize(DeepPlanDe {
            limits: 1,
            leaf: DeepPlanLeaf::Projection { expr_count: 2 },
        })
        .expect("valid Projection with non-empty exprs must deserialize");
        assert!(proj.validate_combined_depth().is_ok());

        let topo = ClusterTopology {
            nodes: vec![
                NodeInfo {
                    node_id: "n0".into(),
                    endpoint: "127.0.0.1:50051".into(),
                    gpus: vec![DeviceId(0), DeviceId(1)],
                    vram_bytes_per_gpu: 80 << 30,
                    rdma_capable: true,
                    nvlink_bandwidth_gbps: 900.0,
                },
                NodeInfo {
                    node_id: "n1".into(),
                    endpoint: "127.0.0.1:50052".into(),
                    gpus: vec![DeviceId(2)],
                    vram_bytes_per_gpu: 80 << 30,
                    rdma_capable: false,
                    nvlink_bandwidth_gbps: 0.0,
                },
            ],
        };
        assert_eq!(topo.total_gpus(), 3);
        assert_eq!(ClusterTopology::default().total_gpus(), 0);
    }
}
