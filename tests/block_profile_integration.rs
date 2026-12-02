use std::collections::BTreeSet;

use magnetar_component_olala::{
    LayerKind,
    block_profile::{BlockWeightSpec, BlockWeightTransform, MiniBlockProfile},
};
use serde_json::Value;

const CONFIG: &[u8] = include_bytes!("fixtures/olala-mini.config.json");

#[test]
fn pinned_block_and_model_plans_match_every_used_checkpoint_tensor() {
    let profile = MiniBlockProfile::from_huggingface_config(CONFIG).unwrap();
    let header: Value =
        serde_json::from_slice(include_bytes!("fixtures/olala-block-header.json")).unwrap();
    let header = header.as_object().unwrap();
    assert_eq!(header.len(), 549);
    let mut seen = BTreeSet::new();
    let mut check = |weight: &BlockWeightSpec| {
        assert!(seen.insert(weight.checkpoint_name.clone()));
        let actual = &header[&weight.checkpoint_name];
        let shape: Vec<usize> = serde_json::from_value(actual["shape"].clone()).unwrap();
        assert_eq!(shape, weight.checkpoint_shape, "{}", weight.checkpoint_name);
        assert_eq!(
            actual["dtype"], weight.checkpoint_dtype,
            "{}",
            weight.checkpoint_name
        );
    };
    for weight in profile.model_weights() {
        check(&weight);
    }
    for layer in 0..36 {
        let plan = profile.plan_layer(layer).unwrap();
        assert_eq!(plan.layer, layer);
        assert_eq!((plan.experts, plan.active_experts), (256, 6));
        assert_eq!((plan.routed_input, plan.routed_intermediate), (384, 768));
        assert_eq!(plan.shared_intermediate, 1536);
        assert_eq!(plan.routed_scaling_factor, 2.45);
        let attention = (layer + 1) % 5 == 0;
        assert_eq!(
            plan.mixer,
            if attention {
                LayerKind::DifferentialTpaAttention
            } else {
                LayerKind::Mamba3
            }
        );
        assert_eq!(plan.attention_gate_bias, attention.then_some(1.15));
        assert_eq!(plan.weights.len(), if attention { 14 } else { 13 });
        for weight in &plan.weights {
            check(weight);
        }
    }
    drop(check);
    assert_eq!(seen.len(), 477);
    // The pinned upstream forward does not use either prosres_scalar buffer.
    for layer in 0..36 {
        for component in ["geodesic_mixer", "geodesic_mlp"] {
            let unused = format!("model.layers.{layer}.{component}.prosres_scalar");
            assert!(header.contains_key(&unused));
            assert!(!seen.contains(&unused));
        }
    }
    assert!(profile.plan_layer(36).is_err());
}

#[test]
fn block_plans_describe_matrix_and_expert_layouts_explicitly() {
    let profile = MiniBlockProfile::from_huggingface_config(CONFIG).unwrap();
    let plan = profile.plan_layer(4).unwrap();
    let get = |suffix: &str| {
        plan.weights
            .iter()
            .find(|weight| weight.checkpoint_name.ends_with(suffix))
            .unwrap()
    };
    let gate = get("gate_proj.weight");
    assert_eq!(gate.checkpoint_shape, [4608, 1536]);
    assert_eq!(gate.operator_shape, [1536, 4608]);
    assert_eq!(gate.transform, BlockWeightTransform::TransposeMatrix);
    let mixer = get("mixer_proj.weight");
    assert_eq!(mixer.checkpoint_shape, [1536, 4608]);
    assert_eq!(mixer.operator_shape, [4608, 1536]);
    let input = get("experts.experts.weight");
    assert_eq!(input.checkpoint_shape, [256, 768, 384]);
    assert_eq!(input.operator_shape, [384, 256 * 768]);
    assert_eq!(input.transform, BlockWeightTransform::PackExpertInput);
    let output = get("experts.output_experts.weight");
    assert_eq!(output.checkpoint_shape, [256, 384, 768]);
    assert_eq!(output.operator_shape, [768, 256 * 384]);
    assert_eq!(output.transform, BlockWeightTransform::PackExpertOutput);
    let scalar = get("geodesic_mixer.scale");
    assert!(scalar.checkpoint_shape.is_empty());
    assert!(scalar.operator_shape.is_empty());
    assert_eq!(scalar.transform, BlockWeightTransform::Identity);
}

#[test]
fn block_profile_rejects_unpinned_configuration_bytes() {
    assert!(MiniBlockProfile::from_huggingface_config(b"{}").is_err());
    let mut changed = CONFIG.to_vec();
    changed.push(b' ');
    assert!(MiniBlockProfile::from_huggingface_config(&changed).is_err());
}
