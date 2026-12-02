//! Non-mixer weight layouts for the exact published Olala mini checkpoint.
//!
//! These plans describe storage and graph-facing shapes; they do not read,
//! authenticate, transpose or allocate weights, nor build a complete model.

use sha2::{Digest, Sha256};

use crate::{ConfigError, LayerKind, LayerLayout};

/// SHA-256 of the checkpoint's unmodified `config.json` at revision b40f8165.
pub const PINNED_MINI_CONFIG_SHA256: &str =
    "f2668c0a369eeb2285e21edb46dd6307c32d55aaaefa985a1abf0eeb73dbd8e3";

const HIDDEN: usize = 1536;
const VOCABULARY: usize = 151_936;
const EXPERTS: usize = 256;
const ACTIVE_EXPERTS: usize = 6;
const ROUTED_INPUT: usize = 384;
const ROUTED_INTERMEDIATE: usize = 768;
const SHARED_INTERMEDIATE: usize = 1536;

/// Layout conversion needed after authenticating and decoding a tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockWeightTransform {
    /// Keep the checkpoint's element order and shape, including scalar shape.
    Identity,
    /// Convert `[output, input]` to `[input, output]`.
    TransposeMatrix,
    /// Convert `[experts, intermediate, input]` to `[input, experts * intermediate]`:
    /// `out[i, e * intermediate + j] = source[e, j, i]`.
    PackExpertInput,
    /// Convert `[experts, output, intermediate]` to `[intermediate, experts * output]`:
    /// `out[j, e * output + i] = source[e, i, j]`.
    PackExpertOutput,
}

/// A checkpoint tensor and the portable operator layout it must be converted to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockWeightSpec {
    pub checkpoint_name: String,
    pub checkpoint_dtype: &'static str,
    pub checkpoint_shape: Vec<usize>,
    pub operator_shape: Vec<usize>,
    pub transform: BlockWeightTransform,
}

/// The non-mixer inputs and router settings for one published decoder layer.
///
/// Routing uses biased sigmoid selection, unbiased selected scores normalized
/// only for multiple experts, and the declared scale. Both the routed and
/// ungated shared expert use ReLU squared. See [`crate::routing::route`].
#[derive(Clone, Debug, PartialEq)]
pub struct BlockPlan {
    pub layer: usize,
    pub mixer: LayerKind,
    /// Attention layers apply SiLU to their elementwise gate after this bias.
    pub attention_gate_bias: Option<f64>,
    pub experts: usize,
    pub active_experts: usize,
    pub routed_input: usize,
    pub routed_intermediate: usize,
    pub shared_intermediate: usize,
    pub routed_scaling_factor: f64,
    pub weights: Vec<BlockWeightSpec>,
}

/// Block layout for one byte-exact configuration, without executing it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MiniBlockProfile {
    layout: LayerLayout,
}

impl MiniBlockProfile {
    /// Reject even unmodeled configuration changes rather than assuming that
    /// another checkpoint has the same block, gate and expert behavior.
    pub fn from_huggingface_config(bytes: &[u8]) -> Result<Self, ConfigError> {
        let digest: String = Sha256::digest(bytes)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        if digest != PINNED_MINI_CONFIG_SHA256 {
            return Err(ConfigError(
                "unsupported Olala mini block configuration".into(),
            ));
        }
        Ok(Self {
            layout: LayerLayout::from_huggingface_config(bytes)?,
        })
    }

    /// The embedding table is used as stored; the LM head is transposed.
    pub fn model_weights(&self) -> Vec<BlockWeightSpec> {
        vec![
            BlockWeightSpec {
                checkpoint_name: "model.embedding.weight".into(),
                checkpoint_dtype: "BF16",
                checkpoint_shape: vec![VOCABULARY, HIDDEN],
                operator_shape: vec![VOCABULARY, HIDDEN],
                transform: BlockWeightTransform::Identity,
            },
            BlockWeightSpec {
                checkpoint_name: "lm_head.weight".into(),
                checkpoint_dtype: "BF16",
                checkpoint_shape: vec![VOCABULARY, HIDDEN],
                operator_shape: vec![HIDDEN, VOCABULARY],
                transform: BlockWeightTransform::TransposeMatrix,
            },
        ]
    }

    /// Plan the projections, geodesic scalars and MoE tensors of a layer.
    /// Mixer-specific tensors are supplied by the separate Mamba-3 and
    /// differential-attention profiles. The checkpoint's `prosres_scalar`
    /// buffers are not read by the pinned upstream forward path.
    pub fn plan_layer(&self, layer: usize) -> Result<BlockPlan, ConfigError> {
        let mixer = *self
            .layout
            .layers()
            .get(layer)
            .ok_or_else(|| ConfigError("Olala block layer is out of range".into()))?;
        let prefix = format!("model.layers.{layer}");
        let scalar = |name: &str| BlockWeightSpec {
            checkpoint_name: format!("{prefix}.{name}"),
            checkpoint_dtype: "F32",
            checkpoint_shape: vec![],
            operator_shape: vec![],
            transform: BlockWeightTransform::Identity,
        };
        let vector = |name: &str, width| BlockWeightSpec {
            checkpoint_name: format!("{prefix}.{name}"),
            checkpoint_dtype: "F32",
            checkpoint_shape: vec![width],
            operator_shape: vec![width],
            transform: BlockWeightTransform::Identity,
        };
        let matrix = |name: &str, dtype, output, input| BlockWeightSpec {
            checkpoint_name: format!("{prefix}.{name}"),
            checkpoint_dtype: dtype,
            checkpoint_shape: vec![output, input],
            operator_shape: vec![input, output],
            transform: BlockWeightTransform::TransposeMatrix,
        };
        let mixer_width = match mixer {
            LayerKind::Mamba3 => 48 * 64,
            LayerKind::DifferentialTpaAttention => 36 * 128,
        };
        let mut weights = vec![matrix("mixer_proj.weight", "BF16", HIDDEN, mixer_width)];
        let attention_gate_bias = if mixer == LayerKind::DifferentialTpaAttention {
            weights.push(matrix("gate_proj.weight", "BF16", mixer_width, HIDDEN));
            Some(1.15)
        } else {
            None
        };
        for component in ["geodesic_mixer", "geodesic_mlp"] {
            weights.push(scalar(&format!("{component}.scale")));
            weights.push(scalar(&format!("{component}.bias")));
        }
        weights.extend([
            matrix("mlp.moe_gate.weight", "F32", EXPERTS, HIDDEN),
            vector("mlp.expert_bias", EXPERTS),
            matrix("mlp.down_proj.weight", "BF16", ROUTED_INPUT, HIDDEN),
            matrix("mlp.up_proj.weight", "BF16", HIDDEN, ROUTED_INPUT),
            BlockWeightSpec {
                checkpoint_name: format!("{prefix}.mlp.experts.experts.weight"),
                checkpoint_dtype: "BF16",
                checkpoint_shape: vec![EXPERTS, ROUTED_INTERMEDIATE, ROUTED_INPUT],
                operator_shape: vec![ROUTED_INPUT, EXPERTS * ROUTED_INTERMEDIATE],
                transform: BlockWeightTransform::PackExpertInput,
            },
            BlockWeightSpec {
                checkpoint_name: format!("{prefix}.mlp.experts.output_experts.weight"),
                checkpoint_dtype: "BF16",
                checkpoint_shape: vec![EXPERTS, ROUTED_INPUT, ROUTED_INTERMEDIATE],
                operator_shape: vec![ROUTED_INTERMEDIATE, EXPERTS * ROUTED_INPUT],
                transform: BlockWeightTransform::PackExpertOutput,
            },
            matrix(
                "mlp.shared_experts.fc_1.weight",
                "BF16",
                SHARED_INTERMEDIATE,
                HIDDEN,
            ),
            matrix(
                "mlp.shared_experts.fc_2.weight",
                "BF16",
                HIDDEN,
                SHARED_INTERMEDIATE,
            ),
        ]);
        Ok(BlockPlan {
            layer,
            mixer,
            attention_gate_bias,
            experts: EXPERTS,
            active_experts: ACTIVE_EXPERTS,
            routed_input: ROUTED_INPUT,
            routed_intermediate: ROUTED_INTERMEDIATE,
            shared_intermediate: SHARED_INTERMEDIATE,
            routed_scaling_factor: 2.45,
            weights,
        })
    }
}
